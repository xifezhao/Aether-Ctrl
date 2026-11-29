# AETHER-Ctrl: Research Artifact

**Taming Mobile LLM Thermal Throttling via Throughput-Capped Predictive Bit-Width Control and Chain-DP Allocation**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Artifact Status: Self-Assessed (Pre-Review)](https://img.shields.io/badge/Artifact%20Status-Self--Assessed%20(Pre--Review)-lightgrey.svg)](ARTIFACT_APPENDIX.md)

> **Review Status Notice**: This repository is a **pre-review research artifact** structured to facilitate independent verification. It has **not** yet undergone external ACM/IEEE Artifact Evaluation, and no external AE badges have been awarded.

## Overview

This repository provides the deterministic, extensible experimental codebase for **AETHER-Ctrl** (v1.1.0), including:
- The Python reference implementation (`src/aether_ctrl/`), native C++17 32-state Lagrangian Chain-DP solver (`cpp/chain_dp_solver.hpp`, `cpp/bench_controller.cpp`), and native C++17 slab/byte-LUT/Linux `mmap`+`mincore`+`madvise` systems microbenchmark (`cpp/bench_slab_os_kernel.cpp`).
- Real CUDA GPU end-to-end KL profiling (`kl_profiler.py`) **and** real autoregressive quantized generation evaluation (`real_gpu_eval.py`) on `Qwen/Qwen2.5-3B-Instruct` (plus `Qwen/Qwen2.5-1.5B-Instruct` for model-switching) across WikiText-2 test perplexity, a 32-task structured AST tool-calling / strict JSON benchmark, and 32 `openai/gsm8k` test problems.
- A physics-grounded multi-device Android thermal, DVFS, Linux page-cache, and UI-contention simulator across 5 device profiles (`Devices A–E`).
- Seven seed-pinned experiment runners (`experiments/exp01_*.py`–`exp07_*.py`) and 12 unit/invariant tests (`tests/`).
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
│   └── models.yaml                   # Model architectures (Qwen2.5-3B, Qwen3-4B, Qwen2.5-1.5B, Llama-3.2-3B)
├── cpp/
│   ├── CMakeLists.txt
│   ├── chain_dp_solver.hpp           # Native C++17 32-state Chain-DP + layered stitching
│   ├── bench_controller.cpp          # Native controller latency microbenchmark (L=36)
│   └── bench_slab_os_kernel.cpp      # Native 4K/16K slab padding, byte-LUT GEMV & Linux mmap/madvise bench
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
│           ├── real_gpu_eval.py      # Real quantized GPU generation on WT-2, AST Tool/JSON & GSM8K
│           └── agentic_eval.py       # CPU-only fallback KL-surrogate fidelity projection
├── experiments/
│   ├── exp01_power_paradox.py        # Fig. 2: Memory-bound power paradox & dynamic power
│   ├── exp02_agentic_sensitivity.py  # Fig. 3, Fig. 6, Table 3: Real GPU KL & generation fidelity
│   ├── exp03_10min_thermal_eval.py   # Fig. 1, Fig. 5, Fig. 8, Tables 2 & 7: 10-min multi-device
│   ├── exp04_stability_pagefault_jank.py  # Table 1, Fig. 7: Thm. 1, page faults, Jank
│   ├── exp05_ablation_speculation_overhead.py # Table 4, self-speculation, C++17 kernel & OS bench
│   ├── exp06_rls_diagnostics.py      # Fig. 9, Assumption A2 MAPE/R^2/RMSE
│   ├── exp07_sensitivity_boundaries.py    # Context length (0.5K–16K) & TPS_tgt (8–30) sweeps
│   └── run_all.py                    # Master deterministic runner + LaTeX/CSV exporter
├── results_colab/results/            # Archived Colab T4 run + PROVENANCE.json
├── scripts/
│   ├── run_all_experiments.sh        # Local one-command reproduction
│   ├── run_colab.sh                  # Automated Google Colab CLI runner
│   └── colab_remote_driver.py        # Remote Colab execution driver
└── tests/                            # 12 unit & mathematical-invariant tests
```

## Scientific Transparency & Separation of Emulated vs. Measured Components

To maintain strict scientific clarity about what is directly measured on hardware/kernels versus modeled in simulation:

1. **Real CUDA GPU Quantized Calibration & End-to-End Generation (`--use-gpu-model`, `table3_fidelity_method = "real_gpu_generation_qwen2.5_3b"`)**:
   - When `--use-gpu-model` is passed on a CUDA runtime (e.g., Google Colab NVIDIA T4), `exp02` loads `Qwen/Qwen2.5-3B-Instruct` ($L=36, N_{\mathrm{kv}}=2$) in FP16 and measures exact single-module end-to-end KL divergences ($\Delta\mathcal{E}_u^{\mathrm{gen/agt}}$) and adjacent pairwise 2-bit couplings ($\Omega_{uv}$), logging offline calibration wall-clock seconds and peak CUDA VRAM (`peak_cuda_vram_mib`).
   - Crucially, `RealGPUBenchmarkEvaluator` (`src/aether_ctrl/calibration/real_gpu_eval.py`) applies exact 2/3/4-bit nested bit-slice quantization to all elastic and GQA K/V modules and runs **real** token-level perplexity on WikiText-2 (`wikitext-2-raw-v1` test split), **real** greedy autoregressive generation on a 32-task structured AST tool-calling / strict JSON benchmark, and **real** greedy generation on 32 `openai/gsm8k` test problems across all Table 3 methods (including `Qwen/Qwen2.5-1.5B-Instruct` for `Model Switch`) and Figure 3(a).
   - **CPU-Only Fallback Disclosure**: On hosts without a CUDA GPU (or when `--use-gpu-model` is omitted), `exp02` falls back cleanly to `AgenticEvaluator` (`"table3_fidelity_method": "kl_calibrated_surrogate_projection"`), explicitly tagging the output JSON so surrogate runs are never conflated with real GPU generation.
2. **Real Native C++17 & Linux Kernel Microbenchmarks (`cpp/bench_controller.cpp`, `cpp/bench_slab_os_kernel.cpp`)**:
   - Directly measures 36-layer 32-state Chain-DP solve latency, exact 4 KiB vs. Android 15/16 16 KiB page-alignment padding (`0.1217%`), host `RLIMIT_MEMLOCK`, single-token GEMV latency across packed INT4 MAC vs. slab-separated MAC vs. byte-indexed LUT (`T-MAC`/`Vec-LUT` style), and real POSIX/Linux `mmap` + `MADV_DONTNEED`/`POSIX_FADV_DONTNEED` eviction + `mincore()` residency + asynchronous `madvise(MADV_WILLNEED)` readahead.
3. **Simulated Multi-Device Android Hardware (`execution_mode = "simulated_android_multi_device"`)**:
   - Five Android device profiles (`Devices A–E`) are simulated via a physics-grounded two-state Cauer RC thermal plant, discrete `devfreq` OPP governors, Linux page-cache/UFS major-fault latency model, and memory-bus UI Jank model (reporting total power, idle-subtracted dynamic power, and fixed 9,000-token total energy in Joules). Every output JSON records `"execution_mode": "simulated_android_multi_device"`.
4. **Archived Colab T4 Run Provenance**:
   - Hardware, software, HuggingFace model commit SHA, command, and scope of the archived run in `results_colab/results/` are documented in [results_colab/results/PROVENANCE.json](results_colab/results/PROVENANCE.json).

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
