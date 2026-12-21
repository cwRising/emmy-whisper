#!/usr/bin/env bash
# Prepare a fresh Ubuntu GPU machine (e.g. a rented RTX 4090) and run the first two checks.
#   bash scripts/setup_gpu_box.sh            # from the repository root, as root or with sudo
# Every step says what it checks; the script stops at the first problem and tells you what to send.
set -euo pipefail
cd "$(dirname "$0")/.."
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
fail() { printf '\n\033[31mSTOP: %s\033[0m\n' "$*"; exit 1; }

say "GPU"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found: this machine has no NVIDIA driver."
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

say "Python 3.12+"
PY=$(command -v python3.13 || command -v python3.12 || command -v python3 || true)
[ -n "$PY" ] || fail "no python3 found."
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || fail "$($PY --version) is too old: Emmy needs 3.12+. Use an Ubuntu 24.04 image or install python3.12."
echo "$PY: $($PY --version)"

say "venv and pip"
if ! "$PY" -m venv --help >/dev/null 2>&1 || ! "$PY" -c 'import ensurepip' 2>/dev/null; then
  ver=$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
  $SUDO apt-get update -qq && $SUDO apt-get install -y -qq "python${ver}-venv" python3-pip build-essential
fi

say "CUDA compiler (for the CUDA front end)"
if command -v nvcc >/dev/null; then nvcc --version | tail -1
else echo "nvcc not found: the CUDA log-mel kernel will be skipped; the Emmy checks still run."; fi

say "Virtual environment and packages (downloads several GB the first time)"
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

say "Native front end: build and test"
make all && make test && make emulate

if command -v nvcc >/dev/null; then
  say "CUDA front end: build"
  pip install -q -e . --no-build-isolation
fi

say "Environment record"
mkdir -p results
python - << 'PY' | tee results/environment.txt
import json, sys
sys.path.insert(0, ".")
from emmy_whisper.common import environment
print(json.dumps(environment(), indent=2))
PY

if command -v nvcc >/dev/null; then
  say "Check 1/2: CUDA front end"
  python scripts/check_frontend.py --n-mels 80 --batch 16 --synthetic 2>&1 | tee results/log_frontend.txt
fi
say "Check 2/2: Whisper encoder with eager, Inductor and Emmy"
python scripts/check_encoder.py --model openai/whisper-tiny --dtype fp16 2>&1 | tee results/log_encoder.txt

say "Done"
echo "Send results/environment.txt, results/log_frontend.txt and results/log_encoder.txt."
echo "Next: bash run_all.sh   (everything, then results/SUMMARY.md)"
