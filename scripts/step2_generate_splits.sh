#!/bin/bash
# Generate random and scaffold train/validation/test split indices for a new seed.
# The seed-42 splits used in the paper are already provided in data/splits/.
# Usage: bash scripts/step2_generate_splits.sh SEED      (SEED != 42)
set -e
if [ "$#" -ne 1 ] || [ "$1" = "42" ]; then
    echo "The paper's seed-42 splits are already provided in data/splits/." >&2
    echo "Specify a different split seed." >&2
    exit 1
fi
SEED="$1"
cd "$(dirname "$0")/.."

CLS="bbbp bace sider clintox tox21 hiv toxcast"
REG="esol freesolv lipo"
OUT_R="data/splits/random"; OUT_S="data/splits/scaffold"
mkdir -p "$OUT_R" "$OUT_S"

for DS in $CLS; do
  python -m magnet.data_preprocessing.random_split   --dataset "$DS" --seed "$SEED" --split-type random   --task-type classification --split-save-dir "$OUT_R"
  python -m magnet.data_preprocessing.scaffold_split --dataset "$DS" --seed "$SEED" --split-type scaffold --task-type classification --split-save-dir "$OUT_S"
done
for DS in $REG; do
  python -m magnet.data_preprocessing.random_split   --dataset "$DS" --seed "$SEED" --split-type random   --task-type regression --split-save-dir "$OUT_R"
  python -m magnet.data_preprocessing.scaffold_split --dataset "$DS" --seed "$SEED" --split-type scaffold --task-type regression --split-save-dir "$OUT_S"
done
echo "Done (seed ${SEED})."
