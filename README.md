# AETHER-Ctrl: Research Artifact

**Taming Mobile LLM Thermal Throttling via Throughput-Capped Predictive Bit-Width Control and Chain-DP Allocation**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Artifact Status: Self-Assessed (Pre-Review)](https://img.shields.io/badge/Artifact%20Status-Self--Assessed%20(Pre--Review)-lightgrey.svg)](ARTIFACT_APPENDIX.md)

> **Review Status Notice**: This repository is a **pre-review research artifact** structured to facilitate independent verification. It has **not** yet undergone external ACM/IEEE Artifact Evaluation, and no external AE badges have been awarded.

## Overview

This repository provides the deterministic, extensible experimental codebase for **AETHER-Ctrl**, including:
- The Python reference implementation (`src/aether_ctrl/`) and native C++17 32-state Lagrangian Chain-DP solver (`cpp/chain_dp_solver.hpp`).
- A physics-grounded multi-device Android thermal, DVFS, Linux page-cache, and UI-contention simulator across 5 device profiles (`Devices A–E`).
- Six seed-pinned experiment runners (`experiments/exp01_*.py`–`exp06_*.py`) and 11 unit/invariant tests (`tests/`).
- Archived Colab T4 GPU experiment outputs (`results_colab/results/`) with a dedicated provenance record (`results_colab/results/PROVENANCE.json`).

### Repository Structure

```text
aether_ctrl_artifact/
├── LICENSE                           # Full Apache-2.0 license text
├── CITATION.cff                      # Machine-readable citation metadata
├── README.md
├── ARTIFACT_APPENDIX.md              # Self-assessed verification checklist (pre-review)
├── Makefile
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── controller_default.yaml       # Table 6 default hyperparameters
│   ├── devices.yaml                  # 5 generalized Android device profiles (Devices A–E)
│   └── models.yaml                   # Model architectures (Llama-3.2-3B, Qwen3-4B, Llama-3.1-8B)
├── cpp/
│   ├── CMakeLists.txt
│   ├── chain_dp_solver.hpp           # Native C++17 32-state Chain-DP + layered stitching
│   └── bench_controller.cpp          # Native controller latency microbenchmark (Sec. 7.5)
├── src/
│   └── aether_ctrl/
│       ├── accounting.py             # Exact traffic & RAM accounting (Eqs. 2–4)
│       ├── difficulty.py             # Grammar-anchored D_t & lambda_sw (Eqs. 16–18)
│       ├── chain_dp.py               # 32-state Chain-DP + stitching + Delta_gap (Prop. 1)
│       ├── thermal_control.py        # Duty-cycle power, Np-step budget, RLS, Thm. 1 guards
│       ├── speculation.py            # Cold-state self-speculation gate (Eq. 23)
│       ├── controller.py             # Algorithm 1 + 7 baselines + ablation variants
│       ├── simulator/                # 2-state RC plant, DVFS/ADPF, VM page faults, UI Jank
│       └── calibration/
│           ├── quantizer.py          # Slab-separated 2/3/4-bit group quantizer
│           ├── kl_profiler.py        # End-to-end final-layer KL & pairwise Omega_uv
│           └── agentic_eval.py       # KL-calibrated surrogate fidelity projection (Table 3)
├── experiments/
│   ├── exp01_power_paradox.py        # Fig. 2: Memory-bound power paradox
│   ├── exp02_agentic_sensitivity.py  # Fig. 3, Fig. 6, Table 3: GPU KL & surrogate fidelity
│   ├── exp03_10min_thermal_eval.py   # Fig. 1, Fig. 5, Fig. 8, Tables 2 & 7: 10-min multi-device
│   ├── exp04_stability_pagefault_jank.py  # Table 1, Fig. 7: Thm. 1, page faults, Jank
│   ├── exp05_ablation_speculation_overhead.py # Table 4, self-speculation, CPU overhead
│   ├── exp06_rls_diagnostics.py      # Fig. 9, Assumption A2 MAPE/R^2/RMSE
│   └── run_all.py                    # Master deterministic runner + LaTeX/CSV exporter
├── results_colab/results/            # Archived Colab T4 run + PROVENANCE.json
├── scripts/
│   ├── run_all_experiments.sh        # Local one-command reproduction
│   ├── run_colab.sh                  # Automated Google Colab CLI runner
│   └── colab_remote_driver.py        # Remote Colab execution driver
└── tests/                            # 11 unit & mathematical-invariant tests
```

## Scientific Transparency, Simulation Scope & Table 3 Disclosure

To maintain strict scientific clarity about what is directly measured versus modeled:

1. **Simulated Multi-Device Android Hardware (`execution_mode = "simulated_android_multi_device"`)**:
   Five Android device profiles (`Devices A–E`) are simulated via a physics-grounded two-state Cauer RC thermal plant, discrete `devfreq` OPP governors, Linux page-cache/UFS major-fault latency model, and memory-bus UI Jank model. Every output JSON records `"execution_mode": "simulated_android_multi_device"`.
2. **Real GPU KL Calibration vs. Surrogate Task-Fidelity Projection (Table 3)**:
   - **Directly measured on GPU (`--use-gpu-model`)**: When `--use-gpu-model` is passed on a CUDA runtime (e.g., Google Colab NVIDIA T4), `src/aether_ctrl/calibration/kl_profiler.py` loads `Qwen/Qwen2.5-3B-Instruct` in FP16 and runs real PyTorch 2/3/4-bit fake-quantized forward passes to measure exact single-module end-to-end KL divergences ($\Delta\mathcal{E}_u^{\mathrm{gen/agt}}$) and adjacent pairwise 2-bit interaction weights ($\Omega_{uv}$), recorded as `"calibration_source": "real_gpu_kl_qwen2.5_3b"`. Without `--use-gpu-model`, `exp02` falls back to a deterministic analytical sensitivity profile (`"calibration_source": "analytical_calibrated"`).
   - **Important Disclosure — Table 3 Benchmark Scores Are KL-Calibrated Surrogate Projections**: `src/aether_ctrl/calibration/agentic_eval.py` (`AgenticEvaluator`) does **not** execute full-dataset inference on the BFCL, GSM8K, or WikiText-2 test sets. Instead, it maps the measured end-to-end KL divergences of each mixed-precision allocation $\bm{\beta}$ to projected BFCL accuracy, strict JSON validity, GSM8K accuracy, and WikiText-2 perplexity via a calibrated exponential degradation model anchored to published 4-bit reference baselines (`76.8%`, `95.4%`, `74.2%`, `7.85`). Output JSONs explicitly tag this as `"table3_fidelity_method": "kl_calibrated_surrogate_projection"`.
3. **Archived Colab T4 Run Provenance**:
   Hardware, software, command, and limitations of the archived run in `results_colab/results/` are documented in [results_colab/results/PROVENANCE.json](results_colab/results/PROVENANCE.json). Future runs of `experiments/run_all.py` automatically log `timestamp_utc`, `git_commit`, `gpu_name`, `cuda_version`, `torch_version`, and HuggingFace model revision SHA into `summary.json`.

## Quickstart

### 1. Local Setup & Unit/Invariant Tests
```bash
python3 -m pip install -r requirements.txt
PYTHONPATH=src pytest -v tests/
```
*(Tip: on Python 3.13/3.14 environments without local C/Fortran build toolchains, install binary wheels via `pip install --only-binary=:all: -r requirements.txt`.)*

### 2. Local CPU Reproduction (Analytical KL Fallback)
```bash
# Fast smoke test (1 trial, 50 budgets)
python3 experiments/run_all.py --mode fast --seed 42 --output-dir results/

# Full suite without CUDA GPU (3 trials, 200 budgets, analytical KL calibration)
python3 experiments/run_all.py --mode full --seed 42 --output-dir results/
```

### 3. Full Reproduction with Real GPU KL Profiling (Matches Archived `results_colab/results/`)
Requires PyTorch + Transformers + a CUDA GPU ($\ge$16 GB VRAM, e.g., NVIDIA T4):
```bash
python3 experiments/run_all.py --mode full --seed 42 --output-dir results/ --use-gpu-model
```

### 4. Automated Google Colab T4 Execution (via `google-colab-cli`)
```bash
pip install google-colab-cli
bash scripts/run_colab.sh --gpu T4 --mode full --seed 42
```

### CLI Options for `experiments/run_all.py`
| Flag | Values / Default | Description |
| :--- | :--- | :--- |
| `--mode` | `fast` \| `full` (default: `full`) | `fast` runs 1 trial & 50 budgets; `full` runs 3 trials & 200 budgets |
| `--use-gpu-model` | boolean flag (default: off) | Enables real `Qwen/Qwen2.5-3B-Instruct` CUDA GPU KL profiling in `exp02` |
| `--seed` | integer (default: `42`) | Master deterministic RNG seed |
| `--output-dir` | path (default: `results`) | Destination directory for `summary.json`, `csv/*.csv`, and `latex_tables/*.tex` |
