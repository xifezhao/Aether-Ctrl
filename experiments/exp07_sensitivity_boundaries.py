"""Experiment 7: Operating-Point Sensitivity & Break-Even Boundaries (E05-01 & F09).

Sweeps two critical mobile operating-point axes on Device A (Pixel-class ODPM profile):
  1. Active context length S in {512, 2048, 4096, 8192, 12288, 16384} tokens:
     quantifies exogenous FP16 KV read traffic share, remaining elastic weight bit-width,
     mean rail power, p5 TPS, and CRITICAL fallback activation fraction (%).
  2. Target interactive throughput cap TPS_tgt in {8, 12, 15, 18, 22, 26, 30} tok/s:
     quantifies active bus duty cycle zeta_k, mean rail power (total & idle-subtracted),
     and pinpoints the exact break-even TPS_tgt where zeta_k -> 1 eliminates pacing savings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from aether_ctrl.accounting import TrafficAccountant
from aether_ctrl.calibration import build_calibrated_tables
from aether_ctrl.controller import run_closed_loop_simulation
from aether_ctrl.simulator import load_controller_config, load_device_profiles, load_model_specs


def run_exp07(output_dir: Path, seed: int = 42) -> Dict:
    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()

    dev_a = devices["device_a_pixel_odpm"]
    m_3b = models["qwen2_5_3b"]
    tables = build_calibrated_tables(m_3b.num_layers, seed=seed)
    acct = TrafficAccountant(m_3b, lock_kv=True)

    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- Sweep 1: Context Length S (512 .. 16K) ----------------
    ctx_grid = [512, 2048, 4096, 8192, 12288, 16384]
    ctx_rows: List[Dict] = []
    min_bpw = acct.effective_avg_bpw(np.full((m_3b.num_layers, 5), 2, dtype=np.int64))
    for s_tok in ctx_grid:
        trace = run_closed_loop_simulation(
            method="aether_rls",
            device=dev_a,
            model_spec=m_3b,
            tables=tables,
            ctrl_cfg=ctrl_cfg,
            duration_s=600.0,
            seed=seed,
            context_len_override=s_tok,
        )
        kv_read = acct.phi_kv_read(s_tok)
        tot_3bit = acct.phi_fixed_bytes + acct.L * float(np.sum(acct.layer_module_bytes[:, 1])) + kv_read
        kv_share_pct = 100.0 * kv_read / max(tot_3bit, 1.0)
        crit_pct = 100.0 * float(np.mean(trace.avg_bpw <= min_bpw + 0.03))
        ctx_rows.append(
            {
                "ctx_k": round(s_tok / 1024.0, 2),
                "ctx_tokens": s_tok,
                "kv_read_share_pct": round(kv_share_pct, 1),
                "mean_bpw": round(trace.mean_bpw, 2),
                "p5_tps": round(trace.p5_tps, 2),
                "mean_power_w": round(trace.mean_rail_power_w, 3),
                "critical_floor_pct": round(crit_pct, 1),
            }
        )
    pd.DataFrame(ctx_rows).to_csv(csv_dir / "fig_sens_ctx.csv", index=False)

    # ---------------- Sweep 2: Target Throughput Cap TPS_tgt (8 .. 30 tok/s) ----------------
    tps_grid = [8.0, 12.0, 15.0, 18.0, 22.0, 26.0, 30.0]
    base_dvfs = run_closed_loop_simulation(
        method="static_4bit_dvfs",
        device=dev_a,
        model_spec=m_3b,
        tables=tables,
        ctrl_cfg=ctrl_cfg,
        duration_s=600.0,
        seed=seed,
    )
    p_dvfs = base_dvfs.mean_rail_power_w

    tps_rows: List[Dict] = []
    breakeven_tps = 30.0
    for tgt in tps_grid:
        cfg_t = dict(ctrl_cfg)
        cfg_t["target_tps"] = float(tgt)
        trace = run_closed_loop_simulation(
            method="aether_rls",
            device=dev_a,
            model_spec=m_3b,
            tables=tables,
            ctrl_cfg=cfg_t,
            duration_s=600.0,
            seed=seed,
        )
        mean_zeta = float(np.mean(trace.duty_cycle_zeta))
        p_rail = trace.mean_rail_power_w
        p_dyn = max(0.0, p_rail - dev_a.p_idle_w)
        saving_pct = 100.0 * (p_dvfs - p_rail) / max(p_dvfs, 1e-6)
        if saving_pct < 2.0 and breakeven_tps == 30.0:
            breakeven_tps = tgt
        tps_rows.append(
            {
                "tps_tgt": tgt,
                "mean_duty_zeta": round(mean_zeta, 3),
                "mean_power_w": round(p_rail, 3),
                "dynamic_power_w": round(p_dyn, 3),
                "power_saving_vs_dvfs_pct": round(saving_pct, 2),
                "p5_tps": round(trace.p5_tps, 2),
            }
        )
    pd.DataFrame(tps_rows).to_csv(csv_dir / "fig_sens_tps.csv", index=False)

    return {
        "context_length_sweep": ctx_rows,
        "tps_target_sweep": tps_rows,
        "static_4bit_dvfs_power_w": round(p_dvfs, 3),
        "idle_power_floor_w": round(dev_a.p_idle_w, 3),
        "approx_breakeven_tps_tgt": breakeven_tps,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_exp07(Path("results")), indent=2))
