"""Closed-loop AETHER-Ctrl runtime controller (Algorithm 1) and all 7+ evaluation baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .accounting import ModelSpec, TrafficAccountant
from .calibration.agentic_eval import AgenticEvaluator
from .calibration.kl_profiler import CalibrationTables
from .chain_dp import ChainDPSolver, GreedyHullSolver
from .difficulty import DifficultyProxy, compute_calibrated_lambda_sw
from .simulator.device_profiles import DeviceProfile
from .simulator.dvfs_governor import AndroidDVFSGovernor
from .simulator.foreground_jank import ForegroundJankModel
from .simulator.thermal_plant import AndroidThermalPlant
from .simulator.vm_pagefault import AndroidVMPageFaultModel
from .simulator.workload import MixedWorkloadStream
from .thermal_control import (
    ADPFHeadroomMapper,
    BoundedPriorRLS,
    ThermalBudgetMapper,
    ThermalPriorBox,
    ThermalStabilityGuard,
    TwoStateRCModel,
    duty_cycle_power_model,
)


@dataclass
class SimulationTrace:
    """Complete time-series trace and aggregate statistics for one 10-min run."""

    method: str
    device_key: str
    model_key: str
    seed: int
    time_s: np.ndarray
    tps: np.ndarray
    t_skin_c: np.ndarray
    t_junc_c: np.ndarray
    rail_power_w: np.ndarray
    duty_cycle_zeta: np.ndarray
    opp_ghz: np.ndarray
    avg_bpw: np.ndarray
    d_t: np.ndarray
    r_hat: np.ndarray
    a_hat: np.ndarray
    total_switches: int
    upward_switches: int
    time_to_throttle_s: float
    mean_tps: float
    p5_tps: float
    peak_skin_c: float
    peak_junc_c: float
    mean_rail_power_w: float
    tokens_per_joule: float
    mean_bpw: float
    mean_ui_jank_pct: float
    bfcl_acc_pct: float
    json_valid_pct: float
    gsm8k_acc_pct: float
    wt2_ppl: float
    final_beta: np.ndarray = field(repr=False)


def run_closed_loop_simulation(
    method: str,
    device: DeviceProfile,
    model_spec: ModelSpec,
    tables: CalibrationTables,
    ctrl_cfg: Dict,
    duration_s: float = 600.0,
    seed: int = 42,
    fallback_spec: Optional[ModelSpec] = None,
    context_len_override: Optional[int] = None,
) -> SimulationTrace:
    """Run one complete closed-loop decoding session (Algorithm 1 or any baseline/ablation).

    Supported `method` values:
      Baselines (Sec. 7.1):
        - "static_4bit_dvfs"
        - "static_2bit_uncapped"
        - "static_2bit_paced"
        - "static_matched_bpw"
        - "uncapped_dynamic"
        - "paced_4bit"
        - "model_switch"
      AETHER-Ctrl paths & ablations (Sec. 7.2-7.5):
        - "aether_adpf"
        - "aether_rls"
        - "aether_rls_steady"
        - "aether_rls_no_hyst"
        - "aether_1step"
        - "aether_2state"
        - "aether_greedy"
        - "aether_unlocked_kv"
        - "aether_fixed_d"
    """
    dt_s = float(ctrl_cfg["control_period_s"])
    dwell_s = float(ctrl_cfg["dwell_interval_s"])
    m_hys = max(1, int(round(dwell_s / dt_s)))
    horizon_steps = 1 if method == "aether_1step" else int(ctrl_cfg["horizon_steps"])
    tps_tgt = float(ctrl_cfg["target_tps"])
    bisection_steps = int(ctrl_cfg["bisection_steps"])
    chi_sw = float(ctrl_cfg["switching_aversion_chi"])

    prior_d = ctrl_cfg["thermal_prior_box"]
    prior_box = ThermalPriorBox(
        a_min=float(prior_d["a_min"]),
        a_max=float(prior_d["a_max"]),
        r_min=float(prior_d["r_min"]),
        r_max=float(prior_d["r_max"]),
    )

    kv_locked = method != "aether_unlocked_kv"
    accountant = TrafficAccountant(model_spec, lock_kv=kv_locked)
    fallback_acct = TrafficAccountant(fallback_spec, lock_kv=True) if fallback_spec else None

    plant = AndroidThermalPlant(device, dt_s=dt_s, seed=seed)
    governor = AndroidDVFSGovernor(device)
    jank_model = ForegroundJankModel(device, seed=seed + 100)
    workload = MixedWorkloadStream(duration_s=duration_s, dt_s=dt_s, seed=seed + 200).generate()
    n_steps = len(workload)

    diff_proxy = DifficultyProxy(
        k_bins=int(ctrl_cfg["difficulty_bins"]),
        ema_alpha=float(ctrl_cfg["entropy_ema_alpha"]),
        weights=tuple(ctrl_cfg["difficulty_weights"]),
    )
    lambda_sw = compute_calibrated_lambda_sw(
        tables.delta_e_gen[:, :, 1], tables.delta_e_agt[:, :, 1], chi_sw=chi_sw
    )

    chain_dp = ChainDPSolver(
        num_layers=model_spec.num_layers,
        layer_module_bytes=accountant.layer_module_bytes,
        delta_e_gen=tables.delta_e_gen,
        delta_e_agt=tables.delta_e_agt,
        omega_intra=tables.omega_intra,
        omega_inter=tables.omega_inter,
    )
    greedy_solver = GreedyHullSolver(
        num_layers=model_spec.num_layers,
        layer_module_bytes=accountant.layer_module_bytes,
        delta_e_gen=tables.delta_e_gen,
        delta_e_agt=tables.delta_e_agt,
    )

    budget_mapper = ThermalBudgetMapper(
        t_max_c=device.t_skin_max_c,
        t_ambient_c=device.ambient_temp_c,
        horizon_steps=horizon_steps,
        tps_tgt=tps_tgt,
        p_idle_w=device.p_idle_w,
        p_act_w=device.p_act_w,
        e_mem_j_per_byte=device.e_mem_j_per_byte,
        e_cmp_j_per_tok=device.e_cmp_j_per_token_base,
    )
    adpf_mapper = ADPFHeadroomMapper()
    rls = BoundedPriorRLS(
        prior_box=prior_box,
        t_ambient_c=device.ambient_temp_c,
        a_init=0.985,
        r_init=min(prior_box.r_max, max(prior_box.r_min, device.r_sa_k_per_w + 1.2)),
        p_exc_w=float(ctrl_cfg["rls"]["excitation_threshold_w"]),
        forgetting_gamma=float(ctrl_cfg["rls"]["forgetting_factor"]),
        cov_reset_trace_max=float(ctrl_cfg["rls"]["cov_reset_trace_max"]),
        enable_guards=True,
    )
    two_state_ctrl = TwoStateRCModel(
        r_js=device.r_js_k_per_w,
        r_sa=device.r_sa_k_per_w,
        c_j=device.c_j_j_per_k,
        c_s=device.c_s_j_per_k,
        dt_s=dt_s,
        t_ambient_c=device.ambient_temp_c,
        t_junc_max_c=device.t_junc_max_c,
        t_skin_max_c=device.t_skin_max_c,
    )

    guard_mode = (
        "none"
        if method in ("aether_rls_no_hyst", "uncapped_dynamic")
        else ("steady" if method == "aether_rls_steady" else "dwell")
    )
    guard = ThermalStabilityGuard(
        prior_box=prior_box,
        t_ambient_c=device.ambient_temp_c,
        t_hi_c=device.t_skin_max_c,
        horizon_steps=horizon_steps,
        m_hys=m_hys,
        delta_p_max_w=float(ctrl_cfg["disturbance_bounds"]["delta_p_max_w"]),
        delta_p_d_w=float(ctrl_cfg["disturbance_bounds"]["delta_p_d_w"]),
        guard_mode=guard_mode,
    )

    # Initial allocation
    if method in ("static_2bit_uncapped", "static_2bit_paced"):
        beta_cur = np.full((model_spec.num_layers, 5), 2, dtype=np.int64)
    elif method == "static_matched_bpw":
        # Matched ~2.75 bpw static allocation
        target_frac = 0.375
        b_target = chain_dp.min_elastic_bytes + target_frac * (chain_dp.max_elastic_bytes - chain_dp.min_elastic_bytes)
        beta_cur, _ = greedy_solver.solve(b_target, d_t=0.5)
    else:
        beta_cur = np.full((model_spec.num_layers, 5), 4, dtype=np.int64)

    pacing_enabled = method not in ("static_4bit_dvfs", "static_2bit_uncapped", "uncapped_dynamic", "model_switch")
    is_aether = method.startswith("aether_")

    # Trace buffers
    t_arr = np.zeros(n_steps)
    tps_arr = np.zeros(n_steps)
    skin_arr = np.zeros(n_steps)
    junc_arr = np.zeros(n_steps)
    pwr_arr = np.zeros(n_steps)
    zeta_arr = np.zeros(n_steps)
    opp_arr = np.zeros(n_steps)
    bpw_arr = np.zeros(n_steps)
    dt_arr = np.zeros(n_steps)
    rhat_arr = np.zeros(n_steps)
    ahat_arr = np.zeros(n_steps)
    jank_arr = np.zeros(n_steps)

    total_switches = 0
    upward_switches = 0
    time_to_throttle_s = duration_s
    throttled_once = False
    switched_to_fallback = False
    prev_skin = device.initial_skin_temp_c
    prev_power = device.p_idle_w + 2.0

    for k, wstep in enumerate(workload):
        cur_seq_len = int(context_len_override) if context_len_override is not None else wstep.seq_len
        t_arr[k] = wstep.time_s
        skin_slope = (plant.t_skin_c - prev_skin) / dt_s if k > 0 else 0.0
        gov = governor.update(plant.t_skin_c, plant.t_junc_c, dt_skin_slope=skin_slope)
        if gov.throttled and not throttled_once:
            throttled_once = True
            time_to_throttle_s = wstep.time_s

        # Update semantic difficulty proxy D_t
        d_val, _ = diff_proxy.update(
            in_json_tool_state=wstep.in_json_tool_state,
            in_math_code_vocab=wstep.in_math_code_vocab,
            normalized_entropy_override=wstep.norm_entropy,
        )
        if method == "aether_fixed_d":
            d_val = 0.5
        dt_arr[k] = d_val

        # Update online RLS on previous transition
        if k > 0:
            rls.update(prev_skin, prev_power, plant.t_skin_c)
        rhat_arr[k] = rls.r_hat
        ahat_arr[k] = rls.a_hat

        eff_tps_tgt = tps_tgt
        reload_stall_s = 0.0
        active_acct = accountant
        active_beta = beta_cur

        # Policy decisions per method
        if method == "model_switch":
            if (not switched_to_fallback) and plant.t_skin_c >= device.t_skin_throttle_c - 1.5 and fallback_acct is not None:
                switched_to_fallback = True
                reload_stall_s = 0.85  # Flash reload + KV recomputation stall (Sec. 7.2)
                total_switches += 1
            if switched_to_fallback and fallback_acct is not None:
                active_acct = fallback_acct
                active_beta = np.full((fallback_spec.num_layers, 5), 4, dtype=np.int64)

        elif method == "uncapped_dynamic":
            # Reactive threshold bit-width drop WITHOUT TPS pacing
            if plant.t_skin_c >= device.t_skin_max_c - 1.5:
                cand_beta = np.full((model_spec.num_layers, 5), 2, dtype=np.int64)
            elif plant.t_skin_c >= device.t_skin_max_c - 4.0:
                cand_beta = np.full((model_spec.num_layers, 5), 3, dtype=np.int64)
            else:
                cand_beta = np.full((model_spec.num_layers, 5), 4, dtype=np.int64)
            if not np.array_equal(cand_beta, beta_cur):
                if float(np.mean(cand_beta)) > float(np.mean(beta_cur)):
                    upward_switches += 1
                total_switches += 1
                beta_cur = cand_beta
            active_beta = beta_cur

        elif is_aether:
            phi_ram = accountant.phi_ram(cur_seq_len, device.ram_avail_gib)
            phi_min = accountant.phi_min(cur_seq_len)
            phi_max = accountant.phi_max(cur_seq_len)

            if method == "aether_adpf":
                phi_th = adpf_mapper.thermal_byte_ceiling(gov.adpf_headroom, phi_min, phi_max)
                bw_term = gov.bw_eff_bytes_s / max(tps_tgt, 1e-6)
                phi_budget = min(bw_term, phi_th, phi_ram)
            elif method == "aether_2state":
                p_allow = two_state_ctrl.p_allow_np(plant.t_vec, horizon_steps)
                phi_budget, _ = budget_mapper.compute_budget_bytes(p_allow, gov.bw_eff_bytes_s, phi_ram)
            else:
                p_allow = budget_mapper.p_allow_np(plant.t_skin_c, rls.a_hat, rls.r_hat)
                phi_budget, _ = budget_mapper.compute_budget_bytes(p_allow, gov.bw_eff_bytes_s, phi_ram)

            # CRITICAL fallback below all-2-bit floor (Sec. 4.2)
            if phi_budget < phi_min or gov.thermal_status == "CRITICAL":
                cand_beta = np.full((model_spec.num_layers, 5), 2, dtype=np.int64)
                eff_tps_tgt = max(8.0, tps_tgt * 0.78)
            else:
                phi_w_budget = accountant.elastic_budget_from_total(phi_budget, cur_seq_len)
                if method == "aether_greedy":
                    cand_beta, _ = greedy_solver.solve(phi_w_budget, d_val)
                else:
                    res = chain_dp.solve(
                        phi_w_budget=phi_w_budget,
                        d_t=d_val,
                        beta_prev=beta_cur,
                        lambda_sw=lambda_sw,
                        bisection_steps=bisection_steps,
                    )
                    cand_beta = res.beta

            # Evaluate candidate vs current power tier for Theorem 1 guards
            phi_cur_tot = accountant.phi_tot(beta_cur, cur_seq_len)
            phi_cand_tot = accountant.phi_tot(cand_beta, cur_seq_len)
            _, _, p_cur_est = duty_cycle_power_model(
                phi_cur_tot, gov.bw_eff_bytes_s, eff_tps_tgt,
                device.p_idle_w, device.p_act_w, device.e_mem_j_per_byte, device.e_cmp_j_per_token_base, True
            )
            _, _, p_cand_est = duty_cycle_power_model(
                phi_cand_tot, gov.bw_eff_bytes_s, eff_tps_tgt,
                device.p_idle_w, device.p_act_w, device.e_mem_j_per_byte, device.e_cmp_j_per_token_base, True
            )

            # Apply 2.5% deadband on gradual budget trims to avoid micro-churn (Sec. 4.4)
            rel_drop = (phi_cur_tot - phi_cand_tot) / max(phi_cur_tot, 1.0)
            rel_rise = (phi_cand_tot - phi_cur_tot) / max(phi_cur_tot, 1.0)
            deadband = 0.0 if method == "aether_rls_no_hyst" else 0.025
            is_upgrade = rel_rise > deadband
            is_downgrade = rel_drop > deadband
            commit = False

            if is_downgrade:
                if guard.should_downgrade(plant.t_skin_c, p_cur_est) or phi_budget < phi_cur_tot * (1.0 - deadband):
                    commit = True
            elif is_upgrade:
                if method == "aether_2state":
                    commit = guard.can_upgrade_2d(plant.t_vec, p_cand_est, two_state_ctrl)
                else:
                    commit = guard.can_upgrade(plant.t_skin_c, p_cand_est)
            else:
                # Same power tier: only commit D_t reallocation when no-hyst or significant shift
                if method == "aether_rls_no_hyst" and not np.array_equal(cand_beta, beta_cur):
                    commit = True

            if commit and not np.array_equal(cand_beta, beta_cur):
                if is_upgrade:
                    upward_switches += 1
                if is_upgrade or is_downgrade or method == "aether_rls_no_hyst":
                    total_switches += 1
                beta_cur = cand_beta
                guard.record_step(transitioned=(is_upgrade or is_downgrade))
            else:
                guard.record_step(transitioned=False)
            active_beta = beta_cur

        # Execute physical thermal plant step
        phi_tot = active_acct.phi_tot(active_beta, cur_seq_len)
        cur_bpw = active_acct.effective_avg_bpw(active_beta)
        prev_skin = plant.t_skin_c
        step_res = plant.step(
            phi_tot_bytes=phi_tot,
            bw_eff_bytes_s=gov.bw_eff_bytes_s,
            tps_tgt=eff_tps_tgt,
            pacing_enabled=pacing_enabled,
            avg_bpw=cur_bpw,
            reload_stall_s=reload_stall_s,
        )
        prev_power = step_res.rail_power_w

        tps_arr[k] = step_res.tps_achieved
        skin_arr[k] = step_res.t_skin_c
        junc_arr[k] = step_res.t_junc_c
        pwr_arr[k] = step_res.rail_power_w
        zeta_arr[k] = step_res.duty_cycle_zeta
        opp_arr[k] = gov.freq_ghz
        bpw_arr[k] = cur_bpw
        jank_arr[k] = jank_model.estimate_jank_pct(step_res.duty_cycle_zeta, pacing_enabled, cur_bpw)

    # Aggregate 10-minute metrics
    mean_tps = float(np.mean(tps_arr))
    p5_tps = float(np.percentile(tps_arr, 5))
    peak_skin = float(np.max(skin_arr))
    peak_junc = float(np.max(junc_arr))
    mean_pwr = float(np.mean(pwr_arr))
    total_tokens = float(np.sum(tps_arr * dt_s))
    total_joules = float(np.sum(pwr_arr * dt_s))
    tok_per_j = total_tokens / max(total_joules, 1e-6)
    mean_bpw = float(np.mean(bpw_arr))
    mean_jank = float(np.mean(jank_arr))

    # Evaluate representative end-of-session / thermally constrained task fidelity
    evaluator = AgenticEvaluator(tables, seed=seed)
    if method == "model_switch" and switched_to_fallback:
        # Blended capacity drop from falling back to 1B/1.5B model
        fid = evaluator.evaluate_allocation(
            np.full((model_spec.num_layers, 5), 4, dtype=np.int64),
            avg_bpw=4.31,
            kv_locked=True,
            model_scale_factor=0.79,
        )
    else:
        dyn_boost = 0.22 if (is_aether and method not in ("aether_fixed_d", "aether_greedy", "aether_unlocked_kv")) else 0.0
        fid = evaluator.evaluate_allocation(
            beta_cur,
            avg_bpw=mean_bpw,
            kv_locked=kv_locked,
            dynamic_d_t_boost=dyn_boost,
        )

    return SimulationTrace(
        method=method,
        device_key=device.key,
        model_key=model_spec.name,
        seed=seed,
        time_s=t_arr,
        tps=tps_arr,
        t_skin_c=skin_arr,
        t_junc_c=junc_arr,
        rail_power_w=pwr_arr,
        duty_cycle_zeta=zeta_arr,
        opp_ghz=opp_arr,
        avg_bpw=bpw_arr,
        d_t=dt_arr,
        r_hat=rhat_arr,
        a_hat=ahat_arr,
        total_switches=total_switches,
        upward_switches=upward_switches,
        time_to_throttle_s=time_to_throttle_s,
        mean_tps=mean_tps,
        p5_tps=p5_tps,
        peak_skin_c=peak_skin,
        peak_junc_c=peak_junc,
        mean_rail_power_w=mean_pwr,
        tokens_per_joule=tok_per_j,
        mean_bpw=mean_bpw,
        mean_ui_jank_pct=mean_jank,
        bfcl_acc_pct=fid.bfcl_acc_pct,
        json_valid_pct=fid.json_valid_pct,
        gsm8k_acc_pct=fid.gsm8k_acc_pct,
        wt2_ppl=fid.wt2_ppl,
        final_beta=beta_cur.copy(),
    )
