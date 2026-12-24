#!/bin/bash
# Self-supervised pre-training of the MAGNET encoder on ZINC250K.
# The released MAGNET encoder was saved at epoch 50.
# Usage: bash scripts/step3_pretrain.sh [GPU]
set -e
GPU=${1:-0}
cd "$(dirname "$0")/.."

python -m magnet.pretrain \
    --gpu "$GPU" \
    --pre-graph-pkl outputs/graphs/zinc250k_graphs.pkl \
    --node-dim 932 --model-dim 256 --num-layers 2 --num-heads 4 \
    --dropout 0.1 --attn-dropout 0.1 --local-gnn-type GATv2 \
    --pe-dim 8 --use-lap-pe 1 --use-degree 1 \
    --proj-hidden-dim 256 --proj-out-dim 128 \
    --pre-lr 4e-4 --pre-batch-size 256 \
    --pre-epochs 100 --stop-after-epoch 50 --save-epochs 25 50 \
    --early-stop 0 --pre-min-delta 0 --pre-patience 10 \
    --node-mask-ratio 0.2 --temperature 0.15 \
    --smiles-graph-temperature 0.2 \
    --gg-weight 0.1 --smiles-graph-weight 0.3 --property-weight 0.3 \
    --seed 42
