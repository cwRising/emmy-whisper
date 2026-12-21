#!/usr/bin/env bash
# Every stage for the given models on the current GPU, then results/SUMMARY.md.
#   bash run_all.sh                                   # tiny and small, fp16
#   MODELS="openai/whisper-large-v3" DTYPE=bf16 FLEURS=low bash run_all.sh
set -uo pipefail
MODELS=${MODELS:-"openai/whisper-tiny openai/whisper-small"}
DTYPE=${DTYPE:-fp16}
FLEURS=${FLEURS:-smoke}          # smoke | low | all | none
GOLDEN=${GOLDEN:-results/emmy_whisper_golden.json}
mkdir -p results
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee results/gpu.txt

make all && make test                                    # C/C++ front end + its tests
pip install -e . --no-build-isolation -q                 # CUDA front end
python scripts/check_frontend.py --n-mels 80 --batch 16
python scripts/check_frontend.py --n-mels 128 --batch 16

for m in $MODELS; do
  python scripts/check_encoder.py --model "$m" --dtype "$DTYPE" --trace "$GOLDEN"
  for tok in 1 8; do
    python scripts/check_layers.py --model "$m" --dtype "$DTYPE" --decode-tokens "$tok" --trace "$GOLDEN"
  done
  python scripts/transcribe_eval.py --model "$m" --dtype "$DTYPE" --limit 32 --frontend cuda
  [ "$FLEURS" != none ] && python scripts/fleurs_eval.py --model "$m" --dtype "$DTYPE" --preset "$FLEURS" --limit 50
done
python scripts/summarize.py
echo "Kernel-level bench of everything Emmy traced:  emmy run --golden $GOLDEN --bench"
