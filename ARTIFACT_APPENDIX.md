# Artifact Appendix (ACM / IEEE Four-Badge Evaluation Guide)

## 1. Abstract & Claimed Badges

This artifact accompanies *"AETHER-Ctrl: Taming Mobile LLM Thermal Throttling via Throughput-Capped Predictive Bit-Width Control and Chain-DP Allocation"*. It is structured for all four ACM/IEEE Artifact Evaluation badges:
1. **Artifacts Available**: Self-contained source code, C++17 reference solver, YAML device/model configs, and scripts with Apache-2.0 license and `CITATION.cff`.
2. **Artifacts Evaluated — Functional**: Verified end-to-end via automated unit/invariant tests (`tests/`) and single-command master runner (`experiments/run_all.py`).
3. **Artifacts Evaluated — Reusable**: Modular Python package (`src/aether_ctrl/`), typed YAML configuration schemas for arbitrary Android devices/LLMs, and narrow C++17 descriptor API (`cpp/chain_dp_solver.hpp`).
4. **Results Reproduced**: Deterministic seed-pinned experiment scripts (`exp01`–`exp06`) regenerating all CSV/JSON artifacts and LaTeX/PGFPlots data tables corresponding to Figures 1–9 and Tables 1–4, 6–7.

## 2. Artifact Checklist (Meta-Information)

- **Algorithm**: $N_p$-step closed-form thermal byte budget, excitation-gated directional-forgetting RLS over $\Theta_{\mathrm{th}}$, Theorem 1 worst-case dwell/steady-state guards, and 32-state Lagrangian Chain-DP with $L+1$ layered stitching.
- **Compilation**: C++17 (`g++` or `clang++`, CMake $\ge$ 3.16) for `cpp/bench_controller.cpp`; Python $\ge$ 3.10.
- **Run-time environment**: Linux / macOS / Google Colab (CPU or NVIDIA T4/L4/A100 GPU via `google-colab-cli`).
- **Metrics**: Mean/p5 TPS, Skin/Junction temp ($^\circ$C), ODPM rail power (W), Tokens/Joule, Time-to-throttle (s), BFCL/JSON/GSM8K/WikiText-2 fidelity, $\Delta_{\mathrm{gap}}$, Spearman $\rho_s$, 10-min switch count, p95/p99 upgrade latency (ms), UI Jank (%), and controller CPU overhead ($\mu$s/ms).
- **Determinism**: Fixed random seeds (`--seed 42`, 3 independent trials `seed + {0, 1, 2}`).

## 3. Verification & Reproduction Workflow

### Step 1: Invariant & Unit Tests (~5 seconds)
```bash
pytest -v tests/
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

### Step 3: Full Experiment Suite (Local or Google Colab)
```bash
# Local / Colab CPU or GPU
python3 experiments/run_all.py --mode full --seed 42 --output-dir results/

# Automated Google Colab execution via google-colab-cli
bash scripts/run_colab.sh --gpu T4 --mode full --seed 42
```

All outputs are written to `results/`:
- `results/summary.json`: Complete structured metrics for all tables and figures.
- `results/csv/*.csv`: PGFPlots-ready CSV files (`fig1_tps.csv`, `fig2_paradox.csv`, ..., `fig9_rls.csv`).
- `results/latex_tables/*.tex`: Auto-generated LaTeX table rows ready for manuscript verification.
