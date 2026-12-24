<div align="center">

# Cross-view structural consensus for interpretable molecular property prediction

**M**ulti-view **A**ggregation of **G**raphs for **N**eural **E**mbedding of **T**opologies

*A multi-view molecular graph learning framework for interpretable molecular
property prediction that integrates BRICS, Junction Tree and Murcko scaffold
decompositions through a unified meta-graph. MAGNET combines cross-view
structural consensus with multi-objective self-supervised pre-training and
ChemBERTa-2-based fine-tuning.*

</div>

## Overview

<p align="center">
  <img src="docs/Overview.png" alt="MAGNET framework overview" width="100%">
</p>

This repository provides the implementation of MAGNET, including meta-graph
construction, pre-training, fine-tuning and evaluation. The raw datasets, split
indices and pre-trained graph encoder used in the paper are also provided.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Operating system | Linux recommended |
| Python 3.10 | Conda recommended. Experiments were conducted with Python 3.10.20. |
| NVIDIA GPU + CUDA | Experiments were conducted with CUDA 12.8. |
| PyTorch + PyTorch Geometric | Install versions compatible with your CUDA toolkit. |
| Hugging Face Hub access | ChemBERTa-2 weights and tokenizer are downloaded automatically on first use. |

---

## Setup

### 1. Environment

```bash
git clone https://github.com/sslim-aidrug/MAGNET.git
cd MAGNET

# create and activate a conda environment
conda create -n magnet python=3.10 -y
conda activate magnet

# install PyTorch for your CUDA toolkit (https://pytorch.org), then
# torch-scatter from the matching PyG wheel index, e.g. for torch 2.11 / CUDA 12.8:
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.11.0+cu128.html

# remaining dependencies
pip install -r requirements.txt
```

All commands below assume that the `magnet` environment is active and that you
are working from the repository root directory.

### 2. Dataset

The raw datasets and split indices used in the paper are provided in the `data/`
directory.

```text
data/
├── raw/
│   ├── zinc250k.csv              # pre-training corpus (249,456 molecules)
│   └── moleculenet/              # 10 downstream benchmarks
│       ├── bbbp.csv  bace.csv  hiv.csv  sider.csv  clintox.csv
│       ├── tox21.csv  toxcast.csv
│       └── esol.csv  freesolv.csv  lipo.csv
└── splits/
    ├── random/<ds>-random-42.npz
    └── scaffold/<ds>-scaffold-42.npz
```

We used ZINC250K for pre-training and ten benchmark datasets from MoleculeNet
for downstream evaluation. Please cite the original data sources when using
these datasets.

---

## Run

### 1. Pre-training

Build meta-graphs from the ZINC250K dataset and pre-train the graph transformer
encoder.

```bash
# Build meta-graphs
bash scripts/step1_build_metagraphs.sh 0 16 zinc250k

# Pre-train the graph transformer encoder
bash scripts/step3_pretrain.sh 0
```

### 2. Downstream fine-tuning

Build meta-graphs for the downstream dataset and fine-tune the pre-trained
encoder. The following example uses BBBP under random splitting with five
training seeds (42-46). Fine-tuned checkpoints and training logs are saved in
`outputs/downstream/random/`. To use scaffold splitting, replace `random` with
`scaffold`.

```bash
# Build meta-graphs using GPU 0 and 16 CPU workers
bash scripts/step1_build_metagraphs.sh 0 16 bbbp

# Fine-tune MAGNET
python -m magnet.finetune \
    --gpu 0 \
    --dataset BBBP \
    --split-type random \
    --pretrained-path outputs/pretrain/pretrained_gps_epoch50.pt
```

Alternatively, the provided pre-trained encoder can be used directly for
fine-tuning.

```bash
bash scripts/step4_finetune.sh 0 BBBP random
```

### 3. Evaluation

For each training run, the checkpoint with the best validation performance is
automatically evaluated on the test set after fine-tuning. Classification and
regression performance are measured by ROC-AUC and RMSE, respectively. For
multi-task classification, ROC-AUC is averaged across tasks containing both
positive and negative labels. Results are reported as the mean ± standard
deviation across five training runs.

---

## Project layout

```text
MAGNET/
├── magnet/                          # MAGNET Python package
│   ├── conf.py                      # Command-line arguments and path configuration
│   ├── common.py                    # Shared utilities and data validation
│   ├── gps_model.py                 # Graph transformer encoder and projection heads
│   ├── hp_defaults.py               # Dataset-specific fine-tuning hyperparameters
│   ├── features.py                  # Whole-molecule features and graph input preparation
│   ├── data/                        # Dataset loading and preprocessing
│   ├── metagraph/                   # Meta-graph construction
│   │   ├── build.py                 # Meta-graph construction entry point
│   │   ├── fragmentation.py         # BRICS, Junction Tree and Murcko fragmentation
│   │   ├── graph_builder.py         # Meta-graph assembly and edge weight computation
│   │   ├── pipeline.py              # Molecular preprocessing and fragmentation
│   │   ├── fragment_smiles.py       # Fragment SMILES selection
│   │   ├── scheme_smiles.py         # Fragment SMILES generation and validation
│   │   ├── node_features.py         # Fragment node feature extraction
│   │   └── pos_encoding.py          # Laplacian positional and degree encodings
│   ├── pretrain.py                  # Multi-objective pre-training on ZINC250K
│   ├── finetune.py                  # Fine-tuning and multi-seed evaluation
│   ├── evaluate.py                  # Test set evaluation using fine-tuned checkpoints
│   └── data_preprocessing/          # Random and scaffold splitting
├── scripts/                         # Scripts for data processing and model training
├── configs/                         # Dataset definitions and fine-tuning configurations
├── checkpoints/pretraining/         # Pre-trained encoder and descriptor normalization statistics
├── data/                            # Raw datasets and split indices
├── docs/Overview.png
├── requirements.txt
├── LICENSE
├── NOTICE
└── README.md
```

Generated meta-graphs, model checkpoints and training logs are stored in the
`outputs/` directory by default.
