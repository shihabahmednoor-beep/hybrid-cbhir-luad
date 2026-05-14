#!/usr/bin/env python
"""
5-Fold Stratified Cross-Validation Script
التحقق المتقاطع الطبقي 5-Fold

Runs the full model with 5-fold stratified CV to provide:
  - Mean ± std for all metrics
  - Confidence intervals
  - Statistical rigor

Usage:
    python scripts/experiments/run_kfold.py --data_dir trainingX --epochs 150
"""

import os
import sys
import json
import argparse
import time
import gc
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import MedicalImageDataset
from data.transforms import get_train_transforms, get_val_transforms
from data.dataloader import TransformSubset
from training import Trainer
from training.metrics import compute_metrics
from models.full_model import create_model


def create_fold_dataloaders(dataset, train_indices, val_indices, args):
    """Create dataloaders for a specific fold."""
    train_transform = get_train_transforms((224, 224))
    val_transform = get_val_transforms((224, 224))

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    # Apply appropriate transforms
    train_dataset = TransformSubset(train_subset, train_transform)
    val_dataset = TransformSubset(val_subset, val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0
    )

    return train_loader, val_loader


def run_single_fold(fold_idx, num_classes, train_loader, val_loader, args, device):
    """Run training for a single fold."""
    print(f"\n{'=' * 70}")
    print(f"  FOLD {fold_idx + 1}/{args.n_folds}")
    print(f"{'=' * 70}")

    # Create fresh model for each fold
    model = create_model(num_classes, model_size='base')
    model = model.to(device)

    output_dir = os.path.join(args.output_dir, f'fold_{fold_idx + 1}')
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        use_amp=not args.no_amp,
        label_smoothing=0.05,
        warmup_epochs=5,
        min_lr=1e-6,
        checkpoint_dir=checkpoint_dir,
        early_stopping_patience=args.patience,
        device=device
    )

    start_time = time.time()
    history = trainer.train()
    train_time = time.time() - start_time

    # Load best model
    best_path = os.path.join(checkpoint_dir, 'best_model.pth')
    if os.path.exists(best_path):
        trainer.load_checkpoint(best_path)

    # Full evaluation
    y_true, y_pred, y_prob = trainer.evaluate_full()
    metrics = compute_metrics(y_pred, y_true, num_classes)

    fold_results = {
        'fold': fold_idx + 1,
        'best_val_acc': trainer.best_val_acc,
        'train_time_minutes': train_time / 60,
        'epochs_trained': len(history['train_loss']),
        'metrics': {},
    }

    # Extract all metrics
    metric_keys = ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro',
                   'recall_macro', 'kappa', 'mcc', 'balanced_accuracy']
    for key in metric_keys:
        if key in metrics:
            fold_results['metrics'][key] = float(metrics[key])

    # Per-class metrics
    fold_results['per_class'] = {}
    for key, val in metrics.items():
        if key.startswith(('f1_label_', 'precision_label_', 'recall_label_')):
            fold_results['per_class'][key] = float(val)

    # Save fold results
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(fold_results, f, indent=2)

    print(f"\n  Fold {fold_idx + 1}: Acc={trainer.best_val_acc:.2f}%, "
          f"F1={fold_results['metrics'].get('f1_macro', 0):.4f}, "
          f"Time={train_time/60:.1f}min")

    # Cleanup
    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return fold_results


def compute_ci(values, confidence=0.95):
    """Compute confidence interval."""
    n = len(values)
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    se = std / np.sqrt(n)
    t_val = stats.t.ppf((1 + confidence) / 2, df=n - 1)
    ci_lower = mean - t_val * se
    ci_upper = mean + t_val * se
    return mean, std, ci_lower, ci_upper


def parse_args():
    parser = argparse.ArgumentParser(description='K-Fold Cross-Validation')
    parser.add_argument('--data_dir', type=str, default='trainingX')
    parser.add_argument('--output_dir', type=str, default='outputs_kfold')
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--no_amp', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load full dataset (no transform - transforms applied per fold)
    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    full_dataset = MedicalImageDataset(data_dir, transform=None)
    classes = full_dataset.classes
    num_classes = len(classes)

    # Get labels for stratification
    labels = np.array([label for _, label in full_dataset.samples])

    print(f"\nDataset: {len(full_dataset)} samples, {num_classes} classes")
    print(f"Class distribution: {np.bincount(labels)}")

    # Stratified K-Fold
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    all_fold_results = []

    for fold_idx, (train_indices, val_indices) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f"\nFold {fold_idx + 1}: Train={len(train_indices)}, Val={len(val_indices)}")

        # Verify stratification
        train_dist = np.bincount(labels[train_indices], minlength=num_classes)
        val_dist = np.bincount(labels[val_indices], minlength=num_classes)
        print(f"  Train distribution: {train_dist}")
        print(f"  Val distribution: {val_dist}")

        # Create fold-specific dataloaders
        train_loader, val_loader = create_fold_dataloaders(
            full_dataset, train_indices, val_indices, args
        )

        # Run fold
        fold_results = run_single_fold(
            fold_idx, num_classes, train_loader, val_loader, args, device
        )
        all_fold_results.append(fold_results)

        # Cleanup dataloaders
        del train_loader, val_loader

    # ============================================================
    # Compute Statistics Across Folds
    # ============================================================
    print("\n" + "=" * 80)
    print("  5-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 80)

    metric_names = ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro',
                    'recall_macro', 'kappa', 'mcc', 'balanced_accuracy']

    summary = {'n_folds': args.n_folds, 'seed': args.seed, 'folds': all_fold_results}
    summary['statistics'] = {}

    print(f"\n{'Metric':<25} {'Mean':>10} {'Std':>10} {'95% CI':>25} {'Per-Fold':>40}")
    print("-" * 110)

    for metric_name in metric_names:
        values = [f['metrics'].get(metric_name, 0) for f in all_fold_results]

        if all(v == 0 for v in values):
            continue

        mean, std, ci_lo, ci_hi = compute_ci(values)
        per_fold_str = ", ".join([f"{v:.4f}" for v in values])

        # Scale accuracy to percentage
        if 'accuracy' in metric_name:
            print(f"{metric_name:<25} {mean:>8.2f}% {std:>8.2f}% "
                  f"[{ci_lo:>8.2f}%, {ci_hi:>8.2f}%]  "
                  f"{per_fold_str}")
        else:
            print(f"{metric_name:<25} {mean:>10.4f} {std:>10.4f} "
                  f"[{ci_lo:>10.4f}, {ci_hi:>10.4f}]  "
                  f"{per_fold_str}")

        summary['statistics'][metric_name] = {
            'mean': float(mean),
            'std': float(std),
            'ci_95_lower': float(ci_lo),
            'ci_95_upper': float(ci_hi),
            'per_fold': [float(v) for v in values]
        }

    # Per-class F1 across folds
    print(f"\n{'Per-Class F1':<25} {'Mean':>10} {'Std':>10}")
    print("-" * 50)

    per_class_keys = set()
    for f in all_fold_results:
        per_class_keys.update(k for k in f.get('per_class', {}).keys() if k.startswith('f1_label_'))

    summary['per_class_statistics'] = {}
    for key in sorted(per_class_keys):
        values = [f.get('per_class', {}).get(key, 0) for f in all_fold_results]
        mean, std, _, _ = compute_ci(values)
        label = key.replace('f1_label_', '')
        print(f"  F1 {label:<20} {mean:>10.4f} {std:>10.4f}")
        summary['per_class_statistics'][key] = {
            'mean': float(mean), 'std': float(std)
        }

    # Training time
    times = [f['train_time_minutes'] for f in all_fold_results]
    total_time = sum(times)
    print(f"\nTotal training time: {total_time:.1f} minutes ({total_time/60:.1f} hours)")
    print(f"Average per fold: {np.mean(times):.1f} minutes")

    # Save summary
    summary_path = os.path.join(args.output_dir, 'kfold_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {summary_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
