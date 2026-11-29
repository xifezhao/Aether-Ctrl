"""Master deterministic experiment runner for AETHER-Ctrl (ACM/IEEE Four-Badge Artifact).

Executes exp01–exp06, writes complete JSON summary + PGFPlots CSVs + LaTeX table snippets.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

# Allow running directly as `python3 experiments/run_all.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

from exp01_power_paradox import run_exp01
from exp02_agentic_sensitivity import run_exp02
from exp03_10min_thermal_eval import run_exp03
from exp04_stability_pagefault_jank import run_exp04
from exp05_ablation_speculation_overhead import run_exp05
from exp06_rls_diagnostics import run_exp06
from exp07_sensitivity_boundaries import run_exp07


def _export_latex_tables(summary: dict, out_dir: Path) -> None:
    tex_dir = out_dir / "latex_tables"
    tex_dir.mkdir(parents=True, exist_ok=True)

    # Table 2 snippet
    t2 = summary["exp03_10min_thermal_eval"]["table2_device_a_llama3b"]
    lines = ["% Auto-generated Table 2 rows from experiments/run_all.py"]
    for key, row in t2.items():
        lines.append(
            f"{key} & {row['mean_tps']:.1f} / {row['p5_tps']:.1f} & "
            f"{row['peak_skin_c']:.1f} & {row['mean_rail_power_w']:.2f} & "
            f"{row['tokens_per_joule']:.2f} & {row['time_to_throttle_s']:.0f} \\\\"
        )
    (tex_dir / "table2_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 3 snippet
    t3 = summary["exp02_agentic_sensitivity"]["table3_matched_bpw_fidelity"]
    lines3 = ["% Auto-generated Table 3 rows from experiments/run_all.py"]
    for key, row in t3.items():
        lines3.append(
            f"{key} & {row['avg_bpw']:.2f} & {row['bfcl_acc_pct']:.1f} & "
            f"{row['json_valid_pct']:.1f} & {row['gsm8k_acc_pct']:.1f} & "
            f"{row['wt2_ppl']:.2f} \\\\"
        )
    (tex_dir / "table3_rows.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")

    # Table 4 snippet
    t4 = summary["exp05_ablation_speculation_overhead"]["table4_component_ablation"]
    lines4 = ["% Auto-generated Table 4 rows from experiments/run_all.py"]
    for key, row in t4.items():
        lines4.append(
            f"{key} & {row['p5_tps']:.1f} & {row['mean_rail_power_w']:.2f} & "
            f"{row['bfcl_acc_pct']:.1f} & {row['switches_10min']:.0f} \\\\"
        )
    (tex_dir / "table4_rows.tex").write_text("\n".join(lines4) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="AETHER-Ctrl Full Reproducibility Suite")
    parser.add_argument("--mode", choices=["fast", "full"], default="full", help="fast=1 trial/50 budgets; full=3 trials/200 budgets")
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    parser.add_argument("--use-gpu-model", action="store_true", help="Enable real HF GPU KL profiling in exp02 if CUDA GPU is available")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_trials = 1 if args.mode == "fast" else 3
    n_budgets = 50 if args.mode == "fast" else 200

    t_start = time.perf_counter()
    print(f"[AETHER-Ctrl] Starting {args.mode} evaluation suite (seed={args.seed}, trials={n_trials}) ...")

    # Collect runtime & GPU provenance for full auditability
    git_commit = "unknown"
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        ver_file = REPO_ROOT / "VERSION_COMMIT.txt"
        if ver_file.exists():
            git_commit = ver_file.read_text(encoding="utf-8").strip() or "unknown"

    gpu_name = None
    cuda_version = None
    torch_version = None
    try:
        import torch  # type: ignore

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    summary = {
        "metadata": {
            "artifact_version": "1.1.0",
            "execution_mode": "simulated_android_multi_device",
            "table3_fidelity_method": "kl_calibrated_surrogate_projection",
            "mode": args.mode,
            "use_gpu_model": bool(args.use_gpu_model),
            "seed": args.seed,
            "n_trials": n_trials,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "git_commit": git_commit,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch_version,
            "cuda_version": cuda_version,
            "gpu_name": gpu_name,
        }
    }

    print("  [1/7] Running exp01: Memory-Bound Power Paradox (Fig. 2) ...")
    summary["exp01_power_paradox"] = run_exp01(out_dir, seed=args.seed, n_trials=n_trials)

    print("  [2/7] Running exp02: Agentic Sensitivity, A1/A3, Table 3 (Figs. 3 & 6) ...")
    summary["exp02_agentic_sensitivity"] = run_exp02(
        out_dir, seed=args.seed, n_budget_samples=n_budgets, use_gpu_model=args.use_gpu_model
    )
    summary["metadata"]["hf_model_id"] = summary["exp02_agentic_sensitivity"].get("hf_model_id")
    summary["metadata"]["hf_model_revision"] = summary["exp02_agentic_sensitivity"].get("hf_model_revision")
    summary["metadata"]["table3_fidelity_method"] = summary["exp02_agentic_sensitivity"].get(
        "table3_fidelity_method", "kl_calibrated_surrogate_projection"
    )

    print("  [3/7] Running exp03: 10-Min Multi-Device Thermal Eval (Figs. 1, 5, 8; Tables 2, 7) ...")
    summary["exp03_10min_thermal_eval"] = run_exp03(out_dir, seed=args.seed, n_trials=n_trials)

    print("  [4/7] Running exp04: Stability, Page Faults & UI Jank (Table 1; Fig. 7) ...")
    summary["exp04_stability_pagefault_jank"] = run_exp04(out_dir, seed=args.seed, n_trials=n_trials)

    print("  [5/7] Running exp05: Ablations, Self-Speculation & Native Kernel Overhead (Table 4) ...")
    summary["exp05_ablation_speculation_overhead"] = run_exp05(out_dir, seed=args.seed, n_trials=n_trials)

    print("  [6/7] Running exp06: Bounded-Prior RLS & RC Residuals (Fig. 9; Assumption A2) ...")
    summary["exp06_rls_diagnostics"] = run_exp06(out_dir, seed=args.seed)

    print("  [7/7] Running exp07: Context Length & TPS_tgt Sensitivity Boundaries ...")
    summary["exp07_sensitivity_boundaries"] = run_exp07(out_dir, seed=args.seed)

    elapsed = round(time.perf_counter() - t_start, 2)
    summary["metadata"]["elapsed_seconds"] = elapsed

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _export_latex_tables(summary, out_dir)
    print(f"[AETHER-Ctrl] Completed in {elapsed}s. Results saved to {summary_path}")


if __name__ == "__main__":
    main()
