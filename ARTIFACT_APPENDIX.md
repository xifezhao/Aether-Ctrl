# Artifact Appendix (Self-Assessed Pre-Review Verification Guide)

> **Important Notice**: This checklist is a **self-assessment prepared by the authors prior to external peer review**. No external ACM/IEEE Artifact Evaluation committee has reviewed or awarded badges to this artifact.

## 1. Abstract & Self-Assessed Readiness

This artifact accompanies *"AETHER-Ctrl: Taming Mobile LLM Thermal Throttling via Throughput-Capped Predictive Bit-Width Control and Chain-DP Allocation"*. It is organized to support independent inspection and reproduction:
1. **Availability**: Self-contained source code, native C++17 reference solver, YAML device/model configs, full Apache-2.0 `LICENSE`, and `CITATION.cff`.
2. **Functionality**: Automated unit/invariant tests (`tests/`) and single-command master runner (`experiments/run_all.py`).
3. **Reusability**: Modular Python package (`src/aether_ctrl/`), typed YAML configuration schemas for arbitrary Android devices/LLMs, and narrow C++17 descriptor API (`cpp/chain_dp_solver.hpp`).
4. **Reproducibility & Scope Disclosure**: Deterministic seed-pinned experiment scripts (`exp01`–`exp07`) regenerating all CSV/JSON artifacts and LaTeX/PGFPlots data tables, with explicit separation between:
   - **Real CUDA GPU end-to-end KL profiling & real quantized autoregressive generation** (`--use-gpu-model`, `Qwen/Qwen2.5-3B-Instruct` & `Qwen/Qwen2.5-1.5B-Instruct`, `table3_fidelity_method = "real_gpu_generation_qwen2.5_3b"` on WikiText-2 PPL, 32-task AST tool-calling / strict JSON, and 32-task GSM8K),
   - **Real native C++17 & Linux kernel microbenchmarks** (`cpp/bench_controller.cpp` and `cpp/bench_slab_os_kernel.cpp`: 36-layer Chain-DP latency, 4K/16K page-alignment padding, byte-LUT vs. bit-unpacking GEMV, and `mmap`/`mincore`/`madvise` page residency), and
   - **Simulated multi-device Android dynamics** (`execution_mode = "simulated_android_multi_device"`, plus CPU-only fallback `kl_calibrated_surrogate_projection` when no CUDA GPU is present).

## 2. Artifact Checklist (Meta-Information)

- **Algorithm**: $N_p$-step closed-form thermal byte budget, excitation-gated directional-forgetting RLS over $\Theta_{\mathrm{th}}$, Theorem 1 worst-case dwell/steady-state guards, and 32-state Lagrangian Chain-DP with $L+1$ layered stitching.
- **Compilation**: C++17 (`g++` or `clang++`, CMake $\ge$ 3.16) for `cpp/bench_controller.cpp`; Python $\ge$ 3.10.
- **Run-time environment**: Linux / macOS / Google Colab (CPU or NVIDIA T4/L4/A100 GPU via `google-colab-cli`).
- **Metrics**: Mean/p5 TPS, Skin/Junction temp ($^\circ$C), ODPM rail power (W), Tokens/Joule, Time-to-throttle (s), real GPU end-to-end KL ($\Delta\mathcal{E}_u, \Omega_{uv}$), KL-projected surrogate BFCL/JSON/GSM8K/WikiText-2 fidelity, $\Delta_{\mathrm{gap}}$, Spearman $\rho_s$, 10-min switch count, p95/p99 upgrade latency (ms), UI Jank (%), and controller CPU overhead ($\mu$s/ms).
- **Determinism**: Fixed random seeds (`--seed 42`, 3 independent trials `seed + {0, 1, 2}`).

## 3. Verification & Reproduction Workflow

### Step 1: Invariant & Unit Tests (~15 seconds)
```bash
PYTHONPATH=src pytest -v tests/
```
Verifies:
- Algebraic equivalence of $\Phi_{\mathrm{RAM}}(S)$ (Eq. 4).
- Exactness of 32-state Chain-DP against brute-force enumeration ($3^{5L}$) on small layers, layered-stitching feasibility, and non-negative weak-duality gap $\Delta_{\mathrm{gap}}$ (Proposition 1).
- Theorem 1 switching stability: zero downgrades inside dwell window $[0, m_{\mathrm{hys}}]$ under Eq. 15, zero post-settling limit cycles under Eq. 16, and upward switch count $\le \lfloor \mathcal{W}_{\mathrm{time}}/\Delta t_{\mathrm{hys}} \rfloor + 1$.
- Multi-device generalization across all 5 Android device profiles (Devices A–E).

### Step 2: Native C++17 Controller Microbenchmark (~3 seconds)
```bash
g++ -O3 -std=c++17 cpp/bench_controller.cpp -o cpp/bench_controller
./cpp/bench_controller
```

### Step 3: Full Experiment Suite (Local CPU or CUDA GPU / Google Colab)
```bash
# Local CPU (analytical KL fallback)
python3 experiments/run_all.py --mode full --seed 42 --output-dir results/

# CUDA GPU (real Qwen2.5-3B-Instruct end-to-end KL profiling; matches archived results_colab/results/)
python3 experiments/run_all.py --mode full --seed 42 --output-dir results/ --use-gpu-model

# Automated Google Colab T4 execution via google-colab-cli
bash scripts/run_colab.sh --gpu T4 --mode full --seed 42
```

All outputs are written to `results/`:
- `results/summary.json`: Complete structured metrics, provenance metadata, and explicit method disclosures.
- `results/csv/*.csv`: PGFPlots-ready CSV files (`fig1_pareto.csv`, `fig2_paradox.csv`, ..., `fig9b_residuals.csv`).
- `results/latex_tables/*.tex`: Auto-generated LaTeX table rows ready for manuscript verification.
