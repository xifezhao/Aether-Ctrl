#!/usr/bin/env bash
# Automated full-experiment execution on Google Colab via google-colab-cli
# Reference: https://developers.googleblog.com/introducing-the-google-colab-cli/
set -euo pipefail

SESSION="aether-ctrl-eval"
GPU_TYPE="T4"
MODE="full"
SEED="42"
USE_GPU_MODEL=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --session) SESSION="$2"; shift 2 ;;
        --gpu) GPU_TYPE="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --use-gpu-model) USE_GPU_MODEL="--use-gpu-model"; shift 1 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if ! command -v colab >/dev/null 2>&1; then
    echo "Error: google-colab-cli ('colab') not found. Install with: pip install google-colab-cli"
    exit 1
fi

ARCHIVE="/tmp/aether_ctrl_artifact.tar.gz"
tar -czf "${ARCHIVE}" --exclude="results" --exclude="__pycache__" --exclude=".pytest_cache" .

echo "=== [1/5] Provisioning Google Colab runtime (${SESSION}, GPU=${GPU_TYPE}) ==="
if [[ "${GPU_TYPE}" == "CPU" ]]; then
    colab new -s "${SESSION}"
else
    colab new -s "${SESSION}" --gpu "${GPU_TYPE}"
fi

trap 'echo "=== Cleaning up Colab session ${SESSION} ==="; colab stop -s "${SESSION}" || true' EXIT

echo "=== [2/5] Uploading artifact archive to Colab ==="
colab upload -s "${SESSION}" "${ARCHIVE}" /content/aether_ctrl_artifact.tar.gz

echo "=== [3/5] Installing dependencies & running pytest + C++17 benchmarks + full suite on Colab ==="
colab exec -s "${SESSION}" --timeout 1800 <<EOF
import os, subprocess, sys
os.makedirs("/content/aether_ctrl_artifact", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/aether_ctrl_artifact.tar.gz", "-C", "/content/aether_ctrl_artifact"], check=True)
os.chdir("/content/aether_ctrl_artifact")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", "datasets", "accelerate"], check=True)
subprocess.run(["g++", "-O3", "-std=c++17", "cpp/bench_controller.cpp", "-o", "cpp/bench_controller"], check=True)
subprocess.run(["./cpp/bench_controller"], check=True)
subprocess.run(["g++", "-O3", "-std=c++17", "cpp/bench_slab_os_kernel.cpp", "-o", "cpp/bench_slab_os_kernel"], check=True)
subprocess.run(["./cpp/bench_slab_os_kernel"], check=True)
env = os.environ.copy()
env["PYTHONPATH"] = "src"
subprocess.run([sys.executable, "-m", "pytest", "-v", "tests/"], check=True, env=env)
cmd = [sys.executable, "experiments/run_all.py", "--mode", "${MODE}", "--seed", "${SEED}", "--output-dir", "results"]
if "${USE_GPU_MODEL}":
    cmd.append("${USE_GPU_MODEL}")
subprocess.run(cmd, check=True, env=env)
subprocess.run(["tar", "-czf", "/content/aether_ctrl_results.tar.gz", "-C", "/content/aether_ctrl_artifact", "results"], check=True)
print("COLAB_RUN_SUCCESS")
EOF

echo "=== [4/5] Downloading results archive from Colab ==="
mkdir -p "${REPO_ROOT}/results_colab"
colab download -s "${SESSION}" /content/aether_ctrl_results.tar.gz "${REPO_ROOT}/results_colab/aether_ctrl_results.tar.gz"
tar -xzf "${REPO_ROOT}/results_colab/aether_ctrl_results.tar.gz" -C "${REPO_ROOT}/results_colab"

echo "=== [5/5] Done! Results downloaded to ${REPO_ROOT}/results_colab/results/ ==="
