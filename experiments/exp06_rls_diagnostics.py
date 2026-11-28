"""Experiment 6: Bounded-Prior RLS Convergence, RC Residuals, and Assumption A2 Validation.

Produces:
  - Fig. 9(a): Online (R_hat, a_hat) trajectories: unconstrained RLS (windup) vs.
               excitation-gated directional-forgetting bounded RLS (fig9a_rls.csv).
  - Fig. 9(b): Multi-step (N_p = 15 steps = 30 s) prediction residual boxplots for
               1st-order RC vs. 2-state junction--skin RC on Skin & Junction sensors (fig9b_residuals.csv).
  - Assumption A2 empirical validation: duty-cycle linear power MAPE / R^2 and RC RMSE.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from aether_ctrl.calibration import build_calibrated_tables
from aether_ctrl.controller import run_closed_loop_simulation
from aether_ctrl.simulator import (
    AndroidThermalPlant,
    load_controller_config,
    load_device_profiles,
    load_model_specs,
)
from aether_ctrl.thermal_control import (
    BoundedPriorRLS,
    ThermalPriorBox,
    TwoStateRCModel,
    duty_cycle_power_model,
)


def _five_num_summary(arr: np.ndarray) -> Dict[str, float]:
    return {
        "lower_whisker": round(float(np.percentile(arr, 5)), 3),
        "lower_quartile": round(float(np.percentile(arr, 25)), 3),
        "median": round(float(np.percentile(arr, 50)), 3),
        "upper_quartile": round(float(np.percentile(arr, 75)), 3),
        "upper_whisker": round(float(np.percentile(arr, 95)), 3),
        "rmse_c": round(float(np.sqrt(np.mean(arr**2))), 3),
    }


def run_exp06(output_dir: Path, seed: int = 42) -> Dict:
    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()

    dev_a = devices["device_a_pixel_odpm"]
    m_3b = models["llama_3_2_3b"]
    tables = build_calibrated_tables(m_3b.num_layers, seed=seed)
    dt_s = float(ctrl_cfg["control_period_s"])

    # Run a 10-minute AETHER-Ctrl session to get realistic power & dual-sensor temperature logs
    trace = run_closed_loop_simulation(
        method="aether_rls", device=dev_a, model_spec=m_3b, tables=tables,
        ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed,
    )

    prior_d = ctrl_cfg["thermal_prior_box"]
    prior_box = ThermalPriorBox(
        a_min=float(prior_d["a_min"]),
        a_max=float(prior_d["a_max"]),
        r_min=float(prior_d["r_min"]),
        r_max=float(prior_d["r_max"]),
    )

    # Replay trace through Unconstrained RLS vs. Excitation-Gated Bounded RLS
    rls_uncon = BoundedPriorRLS(
        prior_box=prior_box, t_ambient_c=dev_a.ambient_temp_c,
        a_init=0.980, r_init=10.0, forgetting_gamma=0.96, enable_guards=False,
    )
    rls_bound = BoundedPriorRLS(
        prior_box=prior_box, t_ambient_c=dev_a.ambient_temp_c,
        a_init=0.980, r_init=10.0,
        p_exc_w=float(ctrl_cfg["rls"]["excitation_threshold_w"]),
        forgetting_gamma=float(ctrl_cfg["rls"]["forgetting_factor"]),
        enable_guards=True,
    )

    n = len(trace.time_s)
    r_unc, a_unc = np.zeros(n), np.zeros(n)
    r_bnd, a_bnd = np.zeros(n), np.zeros(n)
    r_unc[0], a_unc[0] = rls_uncon.r_hat, rls_uncon.a_hat
    r_bnd[0], a_bnd[0] = rls_bound.r_hat, rls_bound.a_hat

    for k in range(1, n):
        a_u, r_u, _ = rls_uncon.update(trace.t_skin_c[k - 1], trace.rail_power_w[k - 1], trace.t_skin_c[k])
        a_b, r_b, _ = rls_bound.update(trace.t_skin_c[k - 1], trace.rail_power_w[k - 1], trace.t_skin_c[k])
        r_unc[k], a_unc[k] = r_u, a_u
        r_bnd[k], a_bnd[k] = r_b, a_b

    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    sample_idx = np.linspace(0, n - 1, 11, dtype=int)
    fig9a_rows = [
        {
            "t": m_idx,
            "r_uncon": round(float(r_unc[idx]), 3),
            "r_bound": round(float(r_bnd[idx]), 3),
            "a_uncon": round(float(a_unc[idx]), 4),
            "a_bound": round(float(a_bnd[idx]), 4),
        }
        for m_idx, idx in enumerate(sample_idx)
    ]
    pd.DataFrame(fig9a_rows).to_csv(csv_dir / "fig9a_rls.csv", index=False)

    # ---------------- Fig. 9(b): 1st-Order RC vs. 2-State RC Multi-Step Prediction Residuals ----------------
    horizon = 15  # 30-second ahead prediction residual
    two_rc = TwoStateRCModel(
        r_js=dev_a.r_js_k_per_w, r_sa=dev_a.r_sa_k_per_w,
        c_j=dev_a.c_j_j_per_k, c_s=dev_a.c_s_j_per_k,
        dt_s=dt_s, t_ambient_c=dev_a.ambient_temp_c,
        t_junc_max_c=dev_a.t_junc_max_c, t_skin_max_c=dev_a.t_skin_max_c,
    )
    a_1st = float(np.median(a_bnd[30:]))
    r_1st = float(np.median(r_bnd[30:]))

    res_1st_skin, res_2st_skin = [], []
    res_1st_junc, res_2st_junc = [], []

    for k in range(n - horizon):
        p_win = float(np.mean(trace.rail_power_w[k : k + horizon]))
        # 1st-order skin prediction
        t_pred_1s = (a_1st**horizon) * trace.t_skin_c[k] + (1.0 - a_1st**horizon) * (dev_a.ambient_temp_c + r_1st * p_win)
        # 1st-order naive junction prediction (using single time constant)
        r_j_eff = dev_a.r_sa_k_per_w + dev_a.r_js_k_per_w
        t_pred_1j = (a_1st**horizon) * trace.t_junc_c[k] + (1.0 - a_1st**horizon) * (dev_a.ambient_temp_c + r_j_eff * p_win)
        # 2-state prediction
        t_vec_k = np.array([trace.t_junc_c[k], trace.t_skin_c[k]])
        t_pred_2 = two_rc.forecast_np(t_vec_k, p_win, horizon)

        res_1st_skin.append(t_pred_1s - trace.t_skin_c[k + horizon])
        res_2st_skin.append(t_pred_2[1] - trace.t_skin_c[k + horizon])
        res_1st_junc.append(t_pred_1j - trace.t_junc_c[k + horizon])
        res_2st_junc.append(t_pred_2[0] - trace.t_junc_c[k + horizon])

    residuals_summary = {
        "first_order_skin": _five_num_summary(np.array(res_1st_skin)),
        "two_state_skin": _five_num_summary(np.array(res_2st_skin)),
        "first_order_junc": _five_num_summary(np.array(res_1st_junc)),
        "two_state_junc": _five_num_summary(np.array(res_2st_junc)),
    }
    pd.DataFrame(
        [{"series": k, **v} for k, v in residuals_summary.items()]
    ).to_csv(csv_dir / "fig9b_residuals.csv", index=False)

    # ---------------- Assumption A2: Duty-Cycle Linear Power Fit (zeta in [0.30, 1.00]) ----------------
    plant = AndroidThermalPlant(dev_a, dt_s=dt_s, seed=seed + 99)
    bw_max = dev_a.max_bw_bytes_s
    zetas = np.linspace(0.30, 1.00, 36)
    p_meas, p_lin = [], []
    for z in zetas:
        phi_tot = (z * bw_max) / 15.0
        _, _, pm = plant.compute_power_and_tps(phi_tot, bw_max, 15.0, True, avg_bpw=2.0 + 2.0 * z)
        _, _, pl = duty_cycle_power_model(
            phi_tot, bw_max, 15.0, dev_a.p_idle_w, dev_a.p_act_w,
            dev_a.e_mem_j_per_byte, dev_a.e_cmp_j_per_token_base, True,
        )
        p_meas.append(pm)
        p_lin.append(pl)

    p_meas_arr = np.array(p_meas)
    p_lin_arr = np.array(p_lin)
    mape = float(np.mean(np.abs(p_meas_arr - p_lin_arr) / np.maximum(p_meas_arr, 1e-6)) * 100.0)
    ss_res = float(np.sum((p_meas_arr - p_lin_arr) ** 2))
    ss_tot = float(np.sum((p_meas_arr - np.mean(p_meas_arr)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-9)

    return {
        "rls_bounded_final_r_hat": round(float(r_bnd[-1]), 3),
        "rls_bounded_final_a_hat": round(float(a_bnd[-1]), 4),
        "rls_unconstrained_max_r_hat": round(float(np.max(r_unc)), 3),
        "rls_prior_box_respected": bool(
            np.all((r_bnd >= prior_box.r_min - 1e-6) & (r_bnd <= prior_box.r_max + 1e-6))
            and np.all((a_bnd >= prior_box.a_min - 1e-6) & (a_bnd <= prior_box.a_max + 1e-6))
        ),
        "rc_prediction_residuals_30s": residuals_summary,
        "assumption_a2_duty_power_fit": {
            "mape_pct": round(mape, 2),
            "r2": round(r2, 4),
        },
    }


if __name__ == "__main__":
    import json
    res = run_exp06(Path("results"))
    print(json.dumps(res, indent=2))
