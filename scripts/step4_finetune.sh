#!/bin/bash
# Fine-tune MAGNET with the dataset-specific configurations in configs/downstream_defaults.yaml.
# Usage: bash scripts/step4_finetune.sh [GPU] [DATASET] [SPLIT]
set -e
GPU=${1:-0}; DATASET=${2:-BBBP}; SPLIT=${3:-random}
cd "$(dirname "$0")/.."

# Run all five training seeds (42-46).
# For a single run, pass --seed to python -m magnet.finetune.
python -m magnet.finetune --gpu "$GPU" --dataset "$DATASET" --split-type "$SPLIT"
