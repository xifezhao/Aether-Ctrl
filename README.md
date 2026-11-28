# AETHER-Ctrl: Official Reproducibility Artifact

**Taming Mobile LLM Thermal Throttling via Throughput-Capped Predictive Bit-Width Control and Chain-DP Allocation**

[![Artifact Available](https://img.shields.io/badge/ACM%20Artifact-Available-blue.svg)](ARTIFACT_APPENDIX.md)
[![Artifact Functional](https://img.shields.io/badge/ACM%20Artifact-Functional-brightgreen.svg)](ARTIFACT_APPENDIX.md)
[![Artifact Reusable](https://img.shields.io/badge/ACM%20Artifact-Reusable-brightgreen.svg)](ARTIFACT_APPENDIX.md)
[![Results Reproduced](https://img.shields.io/badge/ACM%20Artifact-Reproduced-orange.svg)](ARTIFACT_APPENDIX.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-lightgrey.svg)](LICENSE)

## Overview

This repository provides the complete, deterministic, and extensible experimental artifact for **AETHER-Ctrl**, designed to satisfy the **IEEE / ACM Four-Badge Artifact Evaluation** criteria (*Artifacts Available*, *Artifacts Evaluated — Functional*, *Artifacts Evaluated — Reusable*, and *Results Reproduced*).

### Repository Structure

```text
aether_ctrl_artifact/
├── LICENSE
├── CITATION.cff
├── README.md
├── ARTIFACT_APPENDIX.md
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
│       ├── __init__.py
│       ├── accounting.py             # Exact traffic & RAM accounting (Eqs. 2–4)
│       ├── difficulty.py             # Grammar-anchored D_t & lambda_sw (Eqs. 16–18)
│       ├── chain_dp.py               # 32-state Chain-DP + stitching + Delta_gap (Prop. 1)
│       ├── thermal_control.py        # Duty-cycle power, Np-step budget, RLS, Thm. 1 guards
│       ├── speculation.py            # Cold-state self-speculation gate (Eq. 23)
│       ├── controller.py             # Algorithm 1 + 7 baselines + ablation variants
│       ├── simulator/
│       │   ├── __init__.py
│       │   ├── device_profiles.py    # Generalized Android SoC/thermal/memory profiles
│       │   ├── thermal_plant.py      # 2-state Cauer RC plant + bounded disturbances
│       │   ├── dvfs_governor.py      # Vendor DVFS / devfreq OPP + ADPF headroom proxy
│       │   ├── vm_pagefault.py       # Linux page-cache eviction, mlock, madvise model
│       │   ├── foreground_jank.py    # 60/120 Hz UI contention & Jank model
│       │   └── workload.py           # Mixed chat + JSON/tool-calling + math/code stream
│       └── calibration/
│           ├── __init__.py
│           ├── quantizer.py          # Slab-separated 2/3/4-bit group quantizer
│           ├── kl_profiler.py        # End-to-end final-layer KL & pairwise Omega_uv
│           └── agentic_eval.py       # BFCL/JSON/GSM8K/WT-2 evaluation harness
├── experiments/
│   ├── exp01_power_paradox.py        # Fig. 2: Memory-bound power paradox
│   ├── exp02_agentic_sensitivity.py  # Fig. 3, Fig. 6, Table 3: Sensitivity, A1/A3, fidelity
│   ├── exp03_10min_thermal_eval.py   # Fig. 1, Fig. 5, Fig. 8, Tables 2 & 7: 10-min multi-device
│   ├── exp04_stability_pagefault_jank.py  # Table 1, Fig. 7: Thm. 1, page faults, Jank
│   ├── exp05_ablation_speculation_overhead.py # Table 4, self-speculation, CPU overhead
│   ├── exp06_rls_diagnostics.py      # Fig. 9, Assumption A2 MAPE/R^2/RMSE
│   └── run_all.py                    # Master deterministic runner + LaTeX/CSV exporter
├── scripts/
│   ├── run_all_experiments.sh        # Local one-command reproduction
│   └── run_colab.sh                  # Automated Google Colab CLI (google-colab-cli) runner
└── tests/
    ├── test_accounting.py            # Unit tests for Eqs. 2–4
    ├── test_chain_dp.py              # Exactness vs brute-force & Prop. 1 invariants
    ├── test_thermal_guards.py        # Theorem 1 mathematical & simulation invariants
    └── test_e2e_generalization.py    # Multi-device (A–E) determinism & paradox checks
```

## Scientific Transparency & Simulation Scope

To enable universal, hardware-independent reproducibility and cross-device generalization across heterogeneous Android platforms:
1. **Android Hardware Telemetry & SoC Dynamics**: Five distinct Android device profiles (`Device A` Pixel ODPM, `Device B` Flagship Snapdragon/Dimensity ADPF-only, `Device C` Mid-range 6–8 GiB RAM-constrained, `Device D` Compact High-$R_{\mathrm{th}}$ handset, and `Device E` High-thermal-mass tablet) are simulated via a physics-grounded two-state Cauer RC thermal plant, discrete `devfreq` OPP governors, Linux page-cache/UFS major-fault model, and bus-contention UI Jank model. Every output JSON/CSV explicitly records `"execution_mode": "simulated_android_multi_device"` alongside full device parameters and seeds.
2. **Real LLM Quantization & KL / Agentic Evaluation on Colab GPU**: When executed on a GPU runtime (e.g., Google Colab T4/L4/A100 via `google-colab-cli`), `exp02_agentic_sensitivity.py` supports real PyTorch slab-separated 2/3/4-bit fake-quantized forward passes on open-weights GQA models (e.g., `Qwen/Qwen2.5-3B-Instruct` or `meta-llama/Llama-3.2-3B-Instruct`) for exact end-to-end KL calibration ($\Delta\mathcal{E}_u^{\mathrm{gen/agt}}$, $\Omega_{uv}$) and structured JSON/tool-calling accuracy, with a deterministic calibrated fallback mode (`--mode synthetic` or `--mode auto`) for CPU-only verification.

## Quickstart

### Local Smoke Test & Unit Verification
```bash
python3 -m pip install -r requirements.txt
pytest -v tests/
python3 experiments/run_all.py --mode fast --seed 42 --output-dir results/
```

### Full Experiment Suite on Google Colab (via `google-colab-cli`)
```bash
pip install google-colab-cli
bash scripts/run_colab.sh --gpu T4 --mode full --seed 42
```
