#!/bin/bash
# Build the MAGNET cross-view meta-graphs from the raw SMILES CSVs.
# Usage: bash scripts/step1_build_metagraphs.sh [GPU] [WORKERS] [DATASET ...]
set -e
GPU=${1:-0}
WORKERS=${2:-16}
if [ "$#" -gt 2 ]; then shift 2; else set --; fi
cd "$(dirname "$0")/.."

python -m magnet.metagraph.build --gpu "$GPU" --workers "$WORKERS" "$@"

echo "Done. Bundles are in outputs/graphs/<dataset>_graphs.pkl"
