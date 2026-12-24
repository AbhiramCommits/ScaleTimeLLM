#!/usr/bin/env bash
# Verifier training, sweep and cost measurement on real models, on one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-configs/real.yaml}"
COST_CONFIG="${COST_CONFIG:-configs/real_cost.yaml}"
GPU="${GPU:-RTX 4090}"
PRICE="${PRICE:-0.69}"
# FP16 tensor-core peak with FP16 accumulation, no sparsity, from NVIDIA's Ada
# architecture whitepaper. The same card is rated 82.6 without tensor cores.
PEAK_TFLOPS="${PEAK_TFLOPS:-330.3}"
# Containers often see every host core but may only use a few. PyTorch then starts far too
# many threads and the small verifier runs about 20 times slower.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
REUSE=()
[ -f artifacts/verifier_real/data/metadata.json ] && REUSE=(--reuse-data)
step() { echo "=== $(date -u +%T) $*"; }
step verifier
"$PYTHON" -m scaletimellm.cli train-verifier --config "$CONFIG" --train-problems 1500 \
  --eval-problems 300 --k 8 --epochs 15 --artifact-dir artifacts/verifier_real ${REUSE[@]+"${REUSE[@]}"}
step sweep
"$PYTHON" -m scaletimellm.cli sweep --config "$CONFIG"
step measure
"$PYTHON" -m scaletimellm.cli measure --config "$COST_CONFIG" --latency-problems 12 --gpu "$GPU" \
  --gpu-price-per-hour "$PRICE" --gpu-peak-tflops "$PEAK_TFLOPS"
step done
