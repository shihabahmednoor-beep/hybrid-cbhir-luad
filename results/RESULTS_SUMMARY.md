# Results Summary

This file maps each table and figure in the paper to the corresponding JSON file in this directory.

---

## Table II — Overall Classification Performance (WSSS4LUAD)

| Metric | Value | Source |
|--------|-------|--------|
| Accuracy | 85.03% | `main_wsss4luad/metrics_150epoch.json` |
| Balanced Accuracy | 0.8055 | `main_wsss4luad/metrics_150epoch.json` |
| F1 Macro | 0.8116 | `main_wsss4luad/metrics_150epoch.json` |
| F1 Weighted | 0.8503 | `main_wsss4luad/metrics_150epoch.json` |
| Top-3 Accuracy | 99.60% | `main_wsss4luad/metrics_150epoch.json` |
| Cohen's κ | 0.7689 | `main_wsss4luad/metrics_150epoch.json` |
| ECE | 0.0378 | `main_wsss4luad/metrics_150epoch.json` |
| MAP (retrieval) | 0.8323 | `main_wsss4luad/metrics_150epoch.json` |
| MRR (retrieval) | 0.8784 | `main_wsss4luad/metrics_150epoch.json` |

## Table III — Comparison with Baseline Architectures (WSSS4LUAD)

| Model | Accuracy | F1 Macro | Source |
|-------|----------|----------|--------|
| ResNet-50 | 90.18% | 0.8732 | `baselines/results.json` |
| EfficientNet-B0 | 91.18% | 0.8924 | `baselines/results.json` |
| DenseNet-121 | 91.03% | 0.8896 | `baselines/results.json` |
| ConvNeXt-V2 (base) | 85.28% | 0.8020 | `baselines/results.json` |
| Ours | 85.03% | 0.8077 | `main_wsss4luad/metrics_150epoch.json` |

## Table IV — Ablation Study

| Configuration | Accuracy | Δ | Source |
|---------------|----------|---|--------|
| Full model | 85.03% | — | `ablation/ablation_summary.json` |
| − Attention Branch | 82.90% | −2.13 | `ablation/ablation_summary.json` |
| − Adaptive Fusion | 83.69% | −1.34 | `ablation/ablation_summary.json` |
| − CBAM | 84.09% | −0.94 | `ablation/ablation_summary.json` |

## Table V — 5-fold Cross-Validation

| Fold | Accuracy | Source |
|------|----------|--------|
| 1 | 82.65% | `cross_validation/fold_1.json` |
| 2 | 83.78% | `cross_validation/fold_2.json` |
| 3 | 83.91% | `cross_validation/fold_3.json` |
| 4 | 82.56% | `cross_validation/fold_4.json` |
| 5 | 83.85% | `cross_validation/fold_5.json` |
| **Mean ± σ** | **83.35 ± 0.93%** | — |

## Table VII — Class Balancing (Focal Loss + Weighted Sampler)

| Metric | Baseline (CE) | Focal + Sampler | Source |
|--------|---------------|-----------------|--------|
| Overall accuracy | 85.03% | 76.05% | `class_balance/results.json` |
| Balanced accuracy | 0.8055 | 0.7588 | `class_balance/results.json` |
| Tumor recall | 52.17% | 56.09% | `class_balance/results.json` |
| Tumor F1 | 0.5743 | 0.5039 | `class_balance/results.json` |

## Table VIII — Fair External Validation (NCT-CRC-HE-100K → CRC-VAL-HE-7K, all on 10.8K)

| Model | Accuracy | Bal. Acc | F1 Macro | Source |
|-------|----------|----------|----------|--------|
| ResNet-50 | 95.25% | 0.9321 | 0.9317 | `external_nctcrc_fair/resnet50_results.json` |
| EfficientNet-B0 | 95.45% | 0.9309 | 0.9336 | `external_nctcrc_fair/efficientnet_b0_results.json` |
| DenseNet-121 | 94.83% | 0.9230 | 0.9263 | `external_nctcrc_fair/densenet121_results.json` |
| Ours | 85.79% | — | — | (validation-time best checkpoint) |

## Table IX — Reference: Baselines on Full 100K NCT-CRC-HE

| Model | Accuracy | Bal. Acc | F1 Macro | Source |
|-------|----------|----------|----------|--------|
| ResNet-50 | 95.24% | 0.9348 | 0.9336 | `external_nctcrc_full/resnet50_results.json` |
| EfficientNet-B0 | 96.95% | 0.9539 | 0.9569 | `external_nctcrc_full/efficientnet_b0_results.json` |
| DenseNet-121 | 94.97% | 0.9300 | 0.9321 | `external_nctcrc_full/densenet121_results.json` |
| Ours | 85.79% | — | — | `external_nctcrc_full/ours_results.json` |

---

## How to verify

Every claim in the paper can be cross-checked by loading the corresponding JSON:

```python
import json
with open('results/main_wsss4luad/metrics_150epoch.json') as f:
    metrics = json.load(f)
print(metrics)
```
