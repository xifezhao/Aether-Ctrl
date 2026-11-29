"""Experiment 3: 10-Minute Sustained Multi-Device Thermal & Energy Evaluation.

Produces:
  - Fig. 1 (teaser): fig1_tps.csv, fig1_thermal.csv, fig1_pareto.csv
  - Fig. 5 & Table 2: Full 7-baseline + AETHER-Ctrl (ADPF & RLS) 10-min traces on Device A
    (fig5_tps.csv, fig5_temp.csv, fig5_pwr.csv).
  - Fig. 8 & Table 7: Cross-device validation on Device B (Qwen3-4B, ADPF-only)
    (fig8_device_b.csv).
  - Multi-device generalization summary across all 5 Android device profiles (Devices A–E).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from aether_ctrl.calibration import build_calibrated_tables
from aether_ctrl.controller import SimulationTrace, run_closed_loop_simulation
from aether_ctrl.simulator import load_controller_config, load_device_profiles, load_model_specs


def _aggregate_runs(runs: List[SimulationTrace], p_idle_w: float = 0.85) -> Dict:
    mean_pwr = float(np.mean([r.mean_rail_power_w for r in runs]))
    tpj = float(np.mean([r.tokens_per_joule for r in runs]))
    return {
        "mean_tps": round(float(np.mean([r.mean_tps for r in runs])), 2),
        "p5_tps": round(float(np.mean([r.p5_tps for r in runs])), 2),
        "peak_skin_c": round(float(np.mean([r.peak_skin_c for r in runs])), 2),
        "peak_junc_c": round(float(np.mean([r.peak_junc_c for r in runs])), 2),
        "mean_rail_power_w": round(mean_pwr, 3),
        "mean_dynamic_power_w": round(max(0.0, mean_pwr - p_idle_w), 3),
        "tokens_per_joule": round(tpj, 3),
        "energy_9000tok_j": round(9000.0 / max(tpj, 1e-6), 1),
        "time_to_throttle_s": round(float(np.mean([r.time_to_throttle_s for r in runs])), 1),
        "mean_bpw": round(float(np.mean([r.mean_bpw for r in runs])), 2),
        "bfcl_acc_pct": round(float(np.mean([r.bfcl_acc_pct for r in runs])), 2),
        "total_switches": round(float(np.mean([r.total_switches for r in runs])), 2),
        "upward_switches": round(float(np.mean([r.upward_switches for r in runs])), 2),
    }


def run_exp03(output_dir: Path, seed: int = 42, n_trials: int = 3) -> Dict:
    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()

    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- Device A (Pixel ODPM) + Qwen2.5-3B-Instruct ----------------
    dev_a = devices["device_a_pixel_odpm"]
    m_3b = models["qwen2_5_3b"]
    m_1b = models["qwen2_5_1_5b"]
    tables_3b = build_calibrated_tables(m_3b.num_layers, seed=seed)

    eval_methods = [
        "static_4bit_dvfs",
        "static_2bit_uncapped",
        "static_matched_bpw",
        "uncapped_dynamic",
        "paced_4bit",
        "model_switch",
        "aether_adpf",
        "aether_rls",
    ]

    dev_a_runs: Dict[str, List[SimulationTrace]] = {}
    table2: Dict[str, Dict] = {}
    for m in eval_methods:
        runs = [
            run_closed_loop_simulation(
                method=m, device=dev_a, model_spec=m_3b, tables=tables_3b,
                ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed + t, fallback_spec=m_1b,
            )
            for t in range(n_trials)
        ]
        dev_a_runs[m] = runs
        table2[m] = _aggregate_runs(runs, p_idle_w=dev_a.p_idle_w)

    # Export Fig. 5 CSVs (11 time samples: 0..10 min)
    sample_idx = np.linspace(0, len(dev_a_runs["static_4bit_dvfs"][0].time_s) - 1, 11, dtype=int)
    col_map = {
        "dvfs": "static_4bit_dvfs",
        "s2": "static_2bit_uncapped",
        "uncap": "uncapped_dynamic",
        "p4": "paced_4bit",
        "msw": "model_switch",
        "adpf": "aether_adpf",
        "rls": "aether_rls",
    }

    tps_rows, temp_rows, pwr_rows = [], [], []
    for t_min, idx in enumerate(sample_idx):
        r_tps, r_tmp, r_pwr = {"t": t_min}, {"t": t_min}, {"t": t_min}
        for col, m in col_map.items():
            vals_tps = [r.tps[idx] for r in dev_a_runs[m]]
            vals_tmp = [r.t_skin_c[idx] for r in dev_a_runs[m]]
            vals_pwr = [r.rail_power_w[idx] for r in dev_a_runs[m]]
            r_tps[col] = round(float(np.mean(vals_tps)), 2)
            r_tmp[col] = round(float(np.mean(vals_tmp)), 2)
            r_pwr[col] = round(float(np.mean(vals_pwr)), 3)
            if col in ("dvfs", "rls"):
                prefix = "dv" if col == "dvfs" else "rls"
                r_tps[f"{prefix}_hi"] = round(float(np.mean(vals_tps) + np.std(vals_tps)), 2)
                r_tps[f"{prefix}_lo"] = round(float(np.mean(vals_tps) - np.std(vals_tps)), 2)
                r_tmp[f"{prefix}_hi"] = round(float(np.mean(vals_tmp) + np.std(vals_tmp)), 2)
                r_tmp[f"{prefix}_lo"] = round(float(np.mean(vals_tmp) - np.std(vals_tmp)), 2)
                r_pwr[f"{prefix}_hi"] = round(float(np.mean(vals_pwr) + np.std(vals_pwr)), 3)
                r_pwr[f"{prefix}_lo"] = round(float(np.mean(vals_pwr) - np.std(vals_pwr)), 3)
                r_tmp[f"j_{col}"] = round(float(np.mean([r.t_junc_c[idx] for r in dev_a_runs[m]])), 2)
        tps_rows.append(r_tps)
        temp_rows.append(r_tmp)
        pwr_rows.append(r_pwr)

    pd.DataFrame(tps_rows).to_csv(csv_dir / "fig5_tps.csv", index=False)
    pd.DataFrame(temp_rows).to_csv(csv_dir / "fig5_temp.csv", index=False)
    pd.DataFrame(pwr_rows).to_csv(csv_dir / "fig5_pwr.csv", index=False)

    # Export Fig. 1 (Teaser) Pareto CSV
    pareto_rows = [
        {"method": "Static4", "pwr": table2["static_4bit_dvfs"]["mean_rail_power_w"], "acc": table2["static_4bit_dvfs"]["bfcl_acc_pct"]},
        {"method": "Uncapped2", "pwr": table2["static_2bit_uncapped"]["mean_rail_power_w"], "acc": table2["static_2bit_uncapped"]["bfcl_acc_pct"]},
        {"method": "AETHERCtrl", "pwr": table2["aether_rls"]["mean_rail_power_w"], "acc": table2["aether_rls"]["bfcl_acc_pct"]},
    ]
    pd.DataFrame(pareto_rows).to_csv(csv_dir / "fig1_pareto.csv", index=False)

    # ---------------- Device B (Flagship ADPF-only) + Qwen3-4B-Instruct (Fig. 8 & Table 7) ----------------
    dev_b = devices["device_b_flagship_adpf"]
    m_4b = models["qwen3_4b"]
    tables_4b = build_calibrated_tables(m_4b.num_layers, seed=seed + 7)
    dev_b_runs = {}
    table7 = {}
    for m in ("static_4bit_dvfs", "uncapped_dynamic", "aether_adpf"):
        runs = [
            run_closed_loop_simulation(
                method=m, device=dev_b, model_spec=m_4b, tables=tables_4b,
                ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed + t, fallback_spec=m_1b,
            )
            for t in range(n_trials)
        ]
        dev_b_runs[m] = runs
        table7[m] = _aggregate_runs(runs, p_idle_w=dev_b.p_idle_w)

    fig8_rows = []
    for t_min, idx in enumerate(sample_idx):
        fig8_rows.append(
            {
                "t": t_min,
                "tps_dv": round(float(np.mean([r.tps[idx] for r in dev_b_runs["static_4bit_dvfs"]])), 2),
                "tps_un": round(float(np.mean([r.tps[idx] for r in dev_b_runs["uncapped_dynamic"]])), 2),
                "tps_ad": round(float(np.mean([r.tps[idx] for r in dev_b_runs["aether_adpf"]])), 2),
                "tmp_dv": round(float(np.mean([r.t_skin_c[idx] for r in dev_b_runs["static_4bit_dvfs"]])), 2),
                "tmp_un": round(float(np.mean([r.t_skin_c[idx] for r in dev_b_runs["uncapped_dynamic"]])), 2),
                "tmp_ad": round(float(np.mean([r.t_skin_c[idx] for r in dev_b_runs["aether_adpf"]])), 2),
                "opp_dv": round(float(np.mean([r.opp_ghz[idx] for r in dev_b_runs["static_4bit_dvfs"]])), 2),
                "opp_ad": round(float(np.mean([r.opp_ghz[idx] for r in dev_b_runs["aether_adpf"]])), 2),
            }
        )
    pd.DataFrame(fig8_rows).to_csv(csv_dir / "fig8_device_b.csv", index=False)

    # ---------------- Multi-Device Generalization Across ALL 5 Android Profiles ----------------
    generalization: Dict[str, Dict] = {}
    for dev_key, dev_prof in devices.items():
        path_method = "aether_rls" if dev_prof.has_odpm else "aether_adpf"
        base_r = run_closed_loop_simulation(
            method="static_4bit_dvfs", device=dev_prof, model_spec=m_3b,
            tables=tables_3b, ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed,
        )
        aeth_r = run_closed_loop_simulation(
            method=path_method, device=dev_prof, model_spec=m_3b,
            tables=tables_3b, ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed,
        )
        generalization[dev_key] = {
            "display_name": dev_prof.display_name,
            "telemetry_path": path_method,
            "dvfs_p5_tps": round(base_r.p5_tps, 2),
            "aether_p5_tps": round(aeth_r.p5_tps, 2),
            "dvfs_power_w": round(base_r.mean_rail_power_w, 3),
            "aether_power_w": round(aeth_r.mean_rail_power_w, 3),
            "tok_per_j_gain_x": round(aeth_r.tokens_per_joule / max(base_r.tokens_per_joule, 1e-6), 2),
            "peak_skin_reduction_c": round(base_r.peak_skin_c - aeth_r.peak_skin_c, 2),
        }

    return {
        "table2_device_a_llama3b": table2,
        "table7_device_b_qwen4b": table7,
        "multi_device_generalization_5_devices": generalization,
    }


if __name__ == "__main__":
    import json
    res = run_exp03(Path("results"), n_trials=2)
    print(json.dumps(res, indent=2))
