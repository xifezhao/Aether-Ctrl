"""Experiment 1: Memory-Bound Bit-Width--Power Paradox (Observation 1, Fig. 2).

Compares 4-bit (Uncapped), 2-bit (Uncapped), and 2-bit (Paced at TPS_tgt = 15 tok/s)
over 10-minute continuous decoding on Device A (Pixel ODPM) with Llama-3.2-3B-Instruct.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from aether_ctrl.calibration import build_calibrated_tables
from aether_ctrl.controller import run_closed_loop_simulation
from aether_ctrl.simulator import load_controller_config, load_device_profiles, load_model_specs


def run_exp01(output_dir: Path, seed: int = 42, n_trials: int = 3) -> Dict:
    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()

    device_a = devices["device_a_pixel_odpm"]
    model = models["qwen2_5_3b"]
    tables = build_calibrated_tables(model.num_layers, seed=seed)

    methods = {
        "s4": "static_4bit_dvfs",
        "u2": "static_2bit_uncapped",
        "p2": "static_2bit_paced",
    }

    traces_by_key = {}
    for short, m in methods.items():
        runs = [
            run_closed_loop_simulation(
                method=m, device=device_a, model_spec=model, tables=tables,
                ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed + t,
            )
            for t in range(n_trials)
        ]
        traces_by_key[short] = runs

    # Sample at 1-minute grid (0..10 min) for PGFPlots Fig. 2 CSV
    sample_idx = np.linspace(0, len(traces_by_key["s4"][0].time_s) - 1, 11, dtype=int)
    rows = []
    for m_idx, idx in enumerate(sample_idx):
        row = {"t": m_idx}
        for short in ("s4", "u2", "p2"):
            row[f"tps_{short}"] = round(float(np.mean([r.tps[idx] for r in traces_by_key[short]])), 2)
            row[f"pwr_{short}"] = round(float(np.mean([r.rail_power_w[idx] for r in traces_by_key[short]])), 3)
            row[f"tmp_{short}"] = round(float(np.mean([r.t_skin_c[idx] for r in traces_by_key[short]])), 2)
        rows.append(row)

    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_dir / "fig2_paradox.csv", index=False)

    p_s4 = float(np.mean([r.mean_rail_power_w for r in traces_by_key["s4"]]))
    p_u2 = float(np.mean([r.mean_rail_power_w for r in traces_by_key["u2"]]))
    p_p2 = float(np.mean([r.mean_rail_power_w for r in traces_by_key["p2"]]))
    t_s4_peak = float(np.mean([r.peak_skin_c for r in traces_by_key["s4"]]))
    t_u2_peak = float(np.mean([r.peak_skin_c for r in traces_by_key["u2"]]))
    t_p2_peak = float(np.mean([r.peak_skin_c for r in traces_by_key["p2"]]))

    return {
        "device": device_a.display_name,
        "model": model.name,
        "n_trials": n_trials,
        "initial_tps_4bit": round(float(np.mean([r.tps[0] for r in traces_by_key["s4"]])), 2),
        "initial_tps_2bit_uncapped": round(float(np.mean([r.tps[0] for r in traces_by_key["u2"]])), 2),
        "mean_power_4bit_w": round(p_s4, 3),
        "mean_power_2bit_uncapped_w": round(p_u2, 3),
        "mean_power_2bit_paced_w": round(p_p2, 3),
        "idle_power_floor_w": round(device_a.p_idle_w, 3),
        "dynamic_power_4bit_w": round(max(0.0, p_s4 - device_a.p_idle_w), 3),
        "dynamic_power_2bit_paced_w": round(max(0.0, p_p2 - device_a.p_idle_w), 3),
        "paced_power_reduction_pct": round(100.0 * (p_s4 - p_p2) / max(p_s4, 1e-6), 2),
        "peak_skin_4bit_c": round(t_s4_peak, 2),
        "peak_skin_2bit_uncapped_c": round(t_u2_peak, 2),
        "peak_skin_2bit_paced_c": round(t_p2_peak, 2),
        "peak_temp_rise_reduction_c": round(t_s4_peak - t_p2_peak, 2),
    }


if __name__ == "__main__":
    import json
    res = run_exp01(Path("results"))
    print(json.dumps(res, indent=2))
