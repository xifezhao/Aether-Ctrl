#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-full}"
SEED="${2:-42}"
OUT_DIR="${3:-results}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "=== [1/3] Running Pytest Invariant & Unit Test Suite ==="
PYTHONPATH=src python3 -m pytest -v tests/

echo "=== [2/3] Running Native C++17 Chain-DP Microbenchmark ==="
if command -v g++ >/dev/null 2>&1 || command -v clang++ >/dev/null 2>&1; then
    CXX="${CXX:-c++}"
    "${CXX}" -O3 -std=c++17 cpp/bench_controller.cpp -o cpp/bench_controller
    ./cpp/bench_controller
fi

echo "=== [3/3] Running Full AETHER-Ctrl Experiment Suite (${MODE}, seed=${SEED}) ==="
PYTHONPATH=src python3 experiments/run_all.py --mode "${MODE}" --seed "${SEED}" --output-dir "${OUT_DIR}"
