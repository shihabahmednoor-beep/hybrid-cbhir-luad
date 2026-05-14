# Adaptive Multi-Scale Feature Fusion with Hybrid Representation Learning for Histopathological Image Classification and Retrieval

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C.svg)](https://pytorch.org/)

**Authors:** Noora Shihab Ahmed, Farnaz Mahan*, Jaber Karimpour
**Affiliation:** Faculty of Mathematics, Statistics and Computer Science, Computer Science Department, University of Tabriz, Tabriz, Iran
**Corresponding author:** Farnaz Mahan (mahan@tabrizu.ac.ir)

**Repository:** https://github.com/shihabahmednoor-beep/hybrid-cbhir-luad

This repository accompanies the paper submitted to **MDPI Computers (2026)**. It contains the source code, configuration files, lean result artifacts, figures, and the manuscript itself.

---

## 1. Repository Structure

```
mdpi_submission/
├── README.md                  This file
├── LICENSE                    MIT license
├── requirements.txt           Python package requirements
├── environment.yml            Conda environment file
├── src/                       Source code
│   ├── data/                  Dataset and transforms
│   │   ├── dataset.py         MedicalImageDataset, KimiaPatch24CDataset, TripletDataset
│   │   ├── transforms.py      OpenCV-based augmentation
│   │   └── dataloader.py
│   ├── models/                Model components
│   │   ├── backbone/          ConvNeXt V2 + CBAM
│   │   ├── neck/              Adaptive Weighted Fusion
│   │   ├── head/              Hybrid Representation Head
│   │   └── full_model.py      Top-level model assembly
│   ├── modules/               Supporting modules
│   │   ├── explainability/    Grad-CAM
│   │   ├── learning/          Training utilities
│   │   ├── quality/           Calibration (ECE)
│   │   └── search/            FAISS retrieval
│   ├── training/              Training and evaluation
│   │   ├── trainer.py
│   │   ├── losses.py          CE, Focal, Combined, label smoothing
│   │   ├── metrics.py
│   │   └── advanced_metrics.py
│   └── scripts/               Entry points
│       ├── train.py
│       ├── experiments/       Cross-validation, ablation, external validation
│       ├── generate_comparison_figures.py
│       └── generate_professional_figures.py
├── config/                    YAML/JSON configs for experiments
├── notebooks/                 Jupyter notebooks (exploration, demos)
├── results/                   Lean JSON metrics (no checkpoints)
│   ├── main_wsss4luad/        Primary WSSS4LUAD results
│   ├── ablation/              Ablation study results
│   ├── cross_validation/      5-fold CV per-fold metrics
│   ├── external_nctcrc_fair/  Fair external validation (all on 10.8K)
│   ├── external_nctcrc_full/  Baselines on 100K (reference)
│   ├── class_balance/         Focal Loss + Weighted Sampler results
│   └── baselines/             WSSS4LUAD baseline results
├── figures/                   Final paper figures (PDF + PNG)
├── paper/                     Manuscript
│   ├── paper_mdpi.tex         MDPI-formatted LaTeX source
│   ├── paper_mdpi.pdf         MDPI-formatted PDF
│   ├── paper_mdpi.docx        MDPI-formatted Word
│   ├── paper_ieee.tex         IEEE-formatted LaTeX (reference)
│   └── paper_ieee.pdf         IEEE-formatted PDF (reference)
└── docs/                      Additional documentation
```

---

## 2. Installation

### Option A — Conda (recommended)

```bash
conda env create -f environment.yml
conda activate medimg
```

### Option B — pip

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

### GPU support

For training the proposed model (287.96M parameters) on the full datasets we recommend a GPU with at least **16 GB VRAM** (e.g., RTX 4090, A100, H100). For lighter experiments, an RTX 5070 (8 GB) with batch size 4 works for inference and fine-tuning.

PyTorch with CUDA 12.8 (required for Blackwell GPUs such as RTX 5070):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

---

## 3. Data Availability

The datasets are publicly available and **not redistributed in this repository**. Please download them from the official sources below and place them under `data/` (created locally, not tracked in the repository).

### Primary dataset
- **WSSS4LUAD** (10,087 patches, 4 lung tissue classes) — https://wsss4luad.grand-challenge.org/

### External validation datasets
- **NCT-CRC-HE-100K** (100,000 colorectal patches, 9 classes) — https://zenodo.org/record/1214456
- **CRC-VAL-HE-7K** (7,180 colorectal patches, 9 classes) — https://zenodo.org/record/1214456

### Local directory layout
```
data/
├── WSSS4LUAD/
│   ├── normal/
│   ├── stroma/
│   ├── tumor/
│   └── tumor_stroma/
└── NCT-CRC-HE/
    ├── NCT-CRC-HE-100K/    {ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM}/
    └── CRC-VAL-HE-7K/      {ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM}/
```

---

## 4. Reproducing the Results

All entry points are in `src/scripts/`. Outputs are written under `outputs_*/` directories.

### 4.1 Train the proposed model on WSSS4LUAD

```bash
python src/scripts/train.py \
    --data_dir data/WSSS4LUAD \
    --output_dir outputs_main \
    --epochs 150 \
    --batch_size 16 \
    --lr 1e-4 \
    --model_size base
```

Expected result: **85.03% accuracy, F1 macro = 0.8116, MAP = 0.8323, ECE = 0.0378** (see `results/main_wsss4luad/metrics_150epoch.json`).

### 4.2 5-fold cross-validation

```bash
python src/scripts/experiments/run_kfold.py --folds 5
```

Expected: $83.35 \pm 0.93\%$ accuracy (see `results/cross_validation/fold_*.json`).

### 4.3 Ablation study

```bash
python src/scripts/experiments/run_ablation.py
```

Expected: removing the Attention Branch costs $-2.13\%$; Adaptive Fusion costs $-1.34\%$; CBAM costs $-0.94\%$.

### 4.4 External validation on NCT-CRC-HE (fair, 10.8K subsample)

```bash
python src/scripts/experiments/run_nctcrc_fair.py \
    --epochs 10 --patience 4 --batch_size 16
```

Expected (see `results/external_nctcrc_fair/`):
| Model | Accuracy | F1 Macro |
|-------|----------|----------|
| ResNet-50 | 95.25% | 0.9317 |
| EfficientNet-B0 | 95.45% | 0.9336 |
| DenseNet-121 | 94.83% | 0.9263 |
| Ours | 85.79% | — |

### 4.5 Class-imbalance experiment

```bash
python src/scripts/experiments/run_class_balance.py \
    --loss focal --sampler weighted
```

Expected (see `results/class_balance/results.json`): Tumor recall improves from 52.17% to 56.09%, overall accuracy drops to 76.05%.

### 4.6 Regenerate the paper figures

```bash
python src/scripts/generate_comparison_figures.py
python src/scripts/generate_professional_figures.py
```

Outputs in `figures/`.

---

## 5. Pre-Computed Results

All result JSON files referenced by the paper are stored in `results/`. They contain accuracy, balanced accuracy, F1 macro/weighted, training time, train/val sizes, and per-class metrics where applicable. **No checkpoint files are included** (they exceed the repository size budget); checkpoints can be regenerated from the entry points above.

If you need the trained model weights, please contact the corresponding author at mahan@tabrizu.ac.ir.

---

## 6. Hardware Used in the Paper

- **CPU experiments:** Intel laptop CPU (multi-hour training runs for baselines on 10.8K and 100K subsets)
- **GPU experiments:** NVIDIA RTX 5070 Laptop GPU (8 GB VRAM) with PyTorch 2.7.0 + CUDA 12.8
- **Memory:** 32 GB RAM
- **OS:** Windows 11

Training the proposed 287.96M-parameter model on the full 100K NCT-CRC-HE set is bounded by GPU VRAM. For the fair comparison we used the 10.8K stratified subsample (1,200 images per class).

---

## 7. Citation

If you use this code or build on this work, please cite:

```bibtex
@article{ahmed2026multiscale,
  title  = {Adaptive Multi-Scale Feature Fusion with Hybrid Representation Learning for Histopathological Image Classification and Retrieval},
  author = {Ahmed, Noora Shihab and Mahan, Farnaz and Karimpour, Jaber},
  journal= {Computers (MDPI)},
  year   = {2026},
  note   = {To appear},
  url    = {https://github.com/shihabahmednoor-beep/hybrid-cbhir-luad}
}
```

---

## 8. License

This repository is released under the MIT License (see `LICENSE`). The WSSS4LUAD and NCT-CRC-HE datasets retain their original licenses; please follow their terms of use.

---

## 9. Contact

For questions about the code or the paper:

- **Noora Shihab Ahmed** — noora.ahmed1982@gmail.com
- **Farnaz Mahan** (corresponding author) — mahan@tabrizu.ac.ir
- **Jaber Karimpour** — karimpour@tabrizu.ac.ir
