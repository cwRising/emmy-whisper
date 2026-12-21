#!/usr/bin/env bash
# Run every stage for the given models on the current GPU, then summarize.
#   bash run_all.sh                       # tiny and small, fp16
#   MODELS="openai/whisper-large-v3" DTYPE=bf16 bash run_all.sh
set -uo pipefail
MODELS=${MODELS:-"openai/whisper-tiny openai/whisper-small"}
DTYPE=${DTYPE:-fp16}
GOLDEN=${GOLDEN:-results/emmy_whisper_golden.json}
mkdir -p results
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee results/gpu.txt
for m in $MODELS; do
  python scripts/check_encoder.py --model "$m" --dtype "$DTYPE" --trace "$GOLDEN"
  for tok in 1 8; do
    python scripts/check_layers.py --model "$m" --dtype "$DTYPE" --decode-tokens "$tok" --trace "$GOLDEN"
  done
  python scripts/transcribe_eval.py --model "$m" --dtype "$DTYPE" --limit 32
done
python scripts/summarize.py
echo "Kernel-level bench of everything Emmy traced:  emmy run --golden $GOLDEN --bench"
