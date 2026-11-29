"""Remote driver executed on Google Colab VM via `colab exec --timeout 900 -f scripts/colab_remote_driver.py`."""

import os
import subprocess
import sys


def run_stream(cmd, env=None):
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed with exit code {ret}: {cmd}")


os.makedirs("/content/aether_ctrl_artifact", exist_ok=True)
run_stream(["tar", "-xzf", "/content/aether_ctrl_artifact.tar.gz", "-C", "/content/aether_ctrl_artifact"])
os.chdir("/content/aether_ctrl_artifact")

print("=== [Colab VM Hardware Info] ===", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
print(f"Python: {sys.version}", flush=True)

print("\n=== [1/4] Installing dependencies ===", flush=True)
run_stream([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", "datasets", "accelerate"])

env = os.environ.copy()
env["PYTHONPATH"] = "src"
env["PYTHONUNBUFFERED"] = "1"

print("\n=== [2/4] Running Pytest Invariant & Unit Test Suite ===", flush=True)
run_stream([sys.executable, "-m", "pytest", "-v", "tests/"], env=env)

print("\n=== [3/4] Compiling & Running Native C++17 Chain-DP & Slab/OS Kernel Microbenchmarks ===", flush=True)
run_stream(["g++", "-O3", "-std=c++17", "cpp/bench_controller.cpp", "-o", "cpp/bench_controller"])
run_stream(["./cpp/bench_controller"])
run_stream(["g++", "-O3", "-std=c++17", "cpp/bench_slab_os_kernel.cpp", "-o", "cpp/bench_slab_os_kernel"])
run_stream(["./cpp/bench_slab_os_kernel"])

print("\n=== [4/4] Running FULL AETHER-Ctrl Experiment Suite (mode=full, seed=42, 3 trials, --use-gpu-model) ===", flush=True)
run_stream(
    [sys.executable, "-u", "experiments/run_all.py", "--mode", "full", "--seed", "42", "--output-dir", "results", "--use-gpu-model"],
    env=env,
)

run_stream(["tar", "-czf", "/content/aether_ctrl_results.tar.gz", "-C", "/content/aether_ctrl_artifact", "results"])
print("\n=== COLAB_FULL_EXPERIMENT_SUCCESS ===", flush=True)
