"""Experiment 5: Single-Component Ablations (Table 4), Cold-State Self-Speculation, & Overhead.

Produces:
  - Table 4: Single-component ablation of AETHER-Ctrl on Device A (Llama-3.2-3B-Instruct).
  - Self-speculation break-even analysis (Eq. 23, Section 7.5).
  - Controller runtime CPU overhead (Python & native C++17 microbenchmark when compiler available).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict

import numpy as np

from aether_ctrl.accounting import TrafficAccountant
from aether_ctrl.calibration import build_calibrated_tables
from aether_ctrl.chain_dp import ChainDPSolver
from aether_ctrl.controller import run_closed_loop_simulation
from aether_ctrl.difficulty import DifficultyProxy
from aether_ctrl.simulator import load_controller_config, load_device_profiles, load_model_specs
from aether_ctrl.speculation import SelfSpeculationGate


def _run_cpp_benchmark(src_name: str = "bench_controller.cpp", bin_name: str = "bench_controller") -> Dict:
    repo_root = Path(__file__).resolve().parents[1]
    cpp_src = repo_root / "cpp" / src_name
    cpp_bin = repo_root / "cpp" / bin_name
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not cxx or not cpp_src.exists():
        return {"available": False}
    try:
        subprocess.run([cxx, "-O3", "-std=c++17", str(cpp_src), "-o", str(cpp_bin)], check=True, capture_output=True)
        proc = subprocess.run([str(cpp_bin)], check=True, capture_output=True, text=True)
        out = json.loads(proc.stdout.strip())
        out["available"] = True
        return out
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def run_exp05(output_dir: Path, seed: int = 42, n_trials: int = 3) -> Dict:
    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()

    dev_a = devices["device_a_pixel_odpm"]
    m_3b = models["qwen2_5_3b"]
    tables = build_calibrated_tables(m_3b.num_layers, seed=seed)

    # ---------------- Table 4: Single-Component Ablation ----------------
    ablation_variants = [
        ("full_aether_1st_rls", "aether_rls"),
        ("wo_tps_pacing_uncapped", "uncapped_dynamic"),
        ("1step_budget_np1", "aether_1step"),
        ("adpf_headroom_proxy", "aether_adpf"),
        ("2state_junc_skin_rc", "aether_2state"),
        ("greedy_omega0", "aether_greedy"),
        ("unlocked_kv_elastic", "aether_unlocked_kv"),
    ]
    table4 = {}
    for label, m in ablation_variants:
        runs = [
            run_closed_loop_simulation(
                method=m, device=dev_a, model_spec=m_3b, tables=tables,
                ctrl_cfg=ctrl_cfg, duration_s=600.0, seed=seed + t,
            )
            for t in range(n_trials)
        ]
        table4[label] = {
            "p5_tps": round(float(np.mean([r.p5_tps for r in runs])), 2),
            "mean_rail_power_w": round(float(np.mean([r.mean_rail_power_w for r in runs])), 3),
            "bfcl_acc_pct": round(float(np.mean([r.bfcl_acc_pct for r in runs])), 2),
            "switches_10min": round(float(np.mean([r.total_switches for r in runs])), 1),
            "peak_junc_c": round(float(np.mean([r.peak_junc_c for r in runs])), 2),
        }

    # ---------------- Cold-State Self-Speculation Break-Even (Eq. 23) ----------------
    gate = SelfSpeculationGate(n_draft=3, c_draft=0.60, c_verify=1.08, speedup_threshold=1.10)
    spec_results = {
        "n_draft": gate.n_draft,
        "c_draft": gate.c_draft,
        "c_verify_b4": gate.c_verify,
        "break_even_alpha_1_0x": round(gate.break_even_alpha(1.0), 4),
        "gate_threshold_alpha_1_1x": round(gate.break_even_alpha(1.10), 4),
        "structured_json_alpha_0_84_speedup": round(gate.expected_speedup(0.84, 3, 0.60, 1.08), 3),
        "creative_open_alpha_0_62_speedup": round(gate.expected_speedup(0.62, 3, 0.60, 1.08), 3),
    }

    # ---------------- Controller Runtime CPU Overhead ----------------
    acct = TrafficAccountant(m_3b, lock_kv=True)
    dp = ChainDPSolver(
        num_layers=m_3b.num_layers,
        layer_module_bytes=acct.layer_module_bytes,
        delta_e_gen=tables.delta_e_gen,
        delta_e_agt=tables.delta_e_agt,
        omega_intra=tables.omega_intra,
        omega_inter=tables.omega_inter,
    )
    beta_prev = np.full((m_3b.num_layers, 5), 4, dtype=np.int64)
    bud = dp.min_elastic_bytes + 0.375 * (dp.max_elastic_bytes - dp.min_elastic_bytes)

    # Python Chain-DP timing
    t0 = time.perf_counter()
    for _ in range(20):
        dp.solve(bud, d_t=0.625, beta_prev=beta_prev, lambda_sw=0.005, bisection_steps=10)
    py_dp_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    # Per-token semantic difficulty tracking timing (Top-64 EMA + grammar bit)
    proxy = DifficultyProxy()
    top64 = np.linspace(1.0, 0.01, 64)
    t0 = time.perf_counter()
    for _ in range(2000):
        proxy.update(True, False, top64_probs=top64)
    py_token_us = (time.perf_counter() - t0) * 1e6 / 2000.0

    cpp_bench = _run_cpp_benchmark("bench_controller.cpp", "bench_controller")
    slab_os_bench = _run_cpp_benchmark("bench_slab_os_kernel.cpp", "bench_slab_os_kernel")

    return {
        "table4_component_ablation": table4,
        "self_speculation_breakeven": spec_results,
        "controller_overhead": {
            "python_chain_dp_10step_ms": round(py_dp_ms, 3),
            "python_per_token_semantic_us": round(py_token_us, 2),
            "cpp17_native_chain_dp": cpp_bench,
            "slab_os_kernel_microbench": slab_os_bench,
        },
    }


if __name__ == "__main__":
    import json as _json
    res = run_exp05(Path("results"), n_trials=2)
    print(_json.dumps(res, indent=2))
