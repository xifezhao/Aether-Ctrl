"""Experiment 4: Stability (Theorem 1), Upgrade Page-Fault Stalls, and Foreground UI Jank.

Produces:
  - Table 1: Single-token upgrade latency (p50/p95/p99 ms) & major faults across OS memory pressure.
  - Fig. 7(a): 10-min transition counts (No Hyst. vs. Two-Endpoint Dwell Guard vs. Steady Guard)
               vs. Theorem 1 bound floor(600/60) + 1 = 11 (fig7a_switches.csv).
  - Fig. 7(b): Upgrade-step p95/p99 latency on Device C (Naive vs. +lambda_sw vs. Full mlock/madvise)
               (fig7b_faults.csv).
  - Fig. 7(c): Foreground app scrolling Jank (%) during concurrent decoding (fig7c_jank.csv).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from aether_ctrl.calibration import build_calibrated_tables
from aether_ctrl.controller import run_closed_loop_simulation
from aether_ctrl.simulator import (
    AndroidVMPageFaultModel,
    load_controller_config,
    load_device_profiles,
    load_model_specs,
)


def run_exp04(output_dir: Path, seed: int = 42, n_trials: int = 3) -> Dict:
    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()

    dev_a = devices["device_a_pixel_odpm"]
    dev_c = devices["device_c_midrange_ram"]
    m_3b = models["llama_3_2_3b"]
    tables = build_calibrated_tables(m_3b.num_layers, seed=seed)

    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- Fig. 7(a): Theorem 1 Switching Stability on Device A ----------------
    sw_methods = [
        (1, "no_hyst", "aether_rls_no_hyst"),
        (2, "dwell_guard", "aether_rls"),
        (3, "steady_guard", "aether_rls_steady"),
    ]
    fig7a_rows = []
    sw_summary = {}
    for idx, name, m in sw_methods:
        runs = [
            run_closed_loop_simulation(
                method=m, device=dev_a, model_spec=m_3b, tables=tables,
                ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed + t,
            )
            for t in range(n_trials)
        ]
        tot = round(float(np.mean([r.total_switches for r in runs])), 1)
        up = round(float(np.mean([r.upward_switches for r in runs])), 1)
        fig7a_rows.append({"idx": idx, "policy": name, "total": tot, "upward": up})
        sw_summary[name] = {"total_switches": tot, "upward_switches": up, "thm1_bound": 11}
    pd.DataFrame(fig7a_rows).to_csv(csv_dir / "fig7a_switches.csv", index=False)

    # ---------------- Table 1 & Fig. 7(b): Page-Fault Tail Latency on Device C ----------------
    vm_c = AndroidVMPageFaultModel(dev_c, seed=seed)
    base_decode_ms = 42.0  # ~23.8 tok/s active step time before pacing sleep
    # Typical guarded burst upgrade touches ~32 MiB of Refine Slabs; lambda_sw trims churn to ~14 MiB
    # Full control-period madvise(MADV_WILLNEED) lead time = 1.2 s ahead of pointer commit
    full_upgrade_bytes = 32.0 * (1024**2)
    partial_upgrade_bytes = 14.0 * (1024**2)
    n_samples = 200

    def _bench_faults(up_bytes, pressure, use_madvise, use_mlock):
        lats, faults = [], []
        for _ in range(n_samples):
            m = vm_c.simulate_upgrade_step(
                upgraded_bytes=up_bytes,
                base_step_latency_ms=base_decode_ms,
                pressure_level=pressure,
                use_madvise=use_madvise,
                use_mlock_base=use_mlock,
                lead_time_s=1.20,
            )
            lats.append(m.decode_latency_ms)
            faults.append(m.major_faults)
        return {
            "p50_ms": round(float(np.percentile(lats, 50)), 1),
            "p95_ms": round(float(np.percentile(lats, 95)), 1),
            "p99_ms": round(float(np.percentile(lats, 99)), 1),
            "mean_major_faults": int(round(float(np.mean(faults)))),
        }

    table1 = {
        "warm_page_cache_idle": _bench_faults(full_upgrade_bytes, "idle", False, True),
        "moderate_bg_pressure": _bench_faults(full_upgrade_bytes, "moderate", False, False),
        "high_pressure_evicted": _bench_faults(full_upgrade_bytes, "high", False, False),
        "high_pressure_madvise_lead": _bench_faults(full_upgrade_bytes, "high", True, True),
    }

    fig7b_naive = _bench_faults(full_upgrade_bytes, "high", False, False)
    fig7b_lam = _bench_faults(partial_upgrade_bytes, "high", False, False)
    fig7b_full = _bench_faults(partial_upgrade_bytes, "high", True, True)
    pd.DataFrame(
        [
            {"idx": 1, "policy": "naive", "p95": fig7b_naive["p95_ms"], "p99": fig7b_naive["p99_ms"]},
            {"idx": 2, "policy": "plus_lambda_sw", "p95": fig7b_lam["p95_ms"], "p99": fig7b_lam["p99_ms"]},
            {"idx": 3, "policy": "full_mlock_madvise", "p95": fig7b_full["p95_ms"], "p99": fig7b_full["p99_ms"]},
        ]
    ).to_csv(csv_dir / "fig7b_faults.csv", index=False)

    # ---------------- Fig. 7(c): Foreground UI Jank (%) on Device A ----------------
    jank_methods = [
        (1, "uncapped_4bit", "static_4bit_dvfs"),
        (2, "uncapped_2bit", "static_2bit_uncapped"),
        (3, "aether_ctrl", "aether_rls"),
    ]
    fig7c_rows = []
    jank_summary = {}
    for idx, name, m in jank_methods:
        runs = [
            run_closed_loop_simulation(
                method=m, device=dev_a, model_spec=m_3b, tables=tables,
                ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed + t,
            )
            for t in range(n_trials)
        ]
        jk = round(float(np.mean([r.mean_ui_jank_pct for r in runs])), 2)
        fig7c_rows.append({"idx": idx, "method": name, "jank": jk})
        jank_summary[name] = jk
    pd.DataFrame(fig7c_rows).to_csv(csv_dir / "fig7c_jank.csv", index=False)

    return {
        "table1_pagefault_motivation": table1,
        "fig7a_switching_stability": sw_summary,
        "fig7b_device_c_upgrade_latency": {
            "naive": fig7b_naive,
            "plus_lambda_sw": fig7b_lam,
            "full_mlock_madvise": fig7b_full,
            "p99_reduction_pct": round(100.0 * (fig7b_naive["p99_ms"] - fig7b_full["p99_ms"]) / max(fig7b_naive["p99_ms"], 1e-6), 2),
        },
        "fig7c_foreground_ui_jank_pct": jank_summary,
    }


if __name__ == "__main__":
    import json
    res = run_exp04(Path("results"), n_trials=2)
    print(json.dumps(res, indent=2))
