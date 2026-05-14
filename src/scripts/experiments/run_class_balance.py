#!/usr/bin/env python
"""
Class Imbalance Experiments
تجارب موازنة الفئات

Tests strategies to improve Tumor class recall (currently 52.17%):
  1. Baseline (no balancing) - for comparison
  2. Focal Loss (γ=2.0)
  3. Class-Weighted Cross-Entropy
  4. Class-Weighted Sampling (oversampling minority)
  5. Focal Loss + Weighted Sampling (combined)

Usage:
    python scripts/experiments/run_class_balance.py --data_dir trainingX --epochs 150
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
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset, random_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import MedicalImageDataset
from data.transforms import get_train_transforms, get_val_transforms
from data.dataloader import TransformSubset
from training import Trainer
from training.losses import CombinedLoss, FocalLoss, LabelSmoothingLoss
from training.metrics import compute_metrics
from models.full_model import create_model


# ============================================================
# Custom Loss Functions for Class Balancing
# ============================================================

class WeightedCrossEntropyLoss(nn.Module):
    """Cross-entropy with per-class weights (inverse frequency)."""

    def __init__(self, class_weights, label_smoothing=0.05):
        super().__init__()
        self.register_buffer('class_weights', class_weights)
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        return nn.functional.cross_entropy(
            inputs, targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing
        )


class WeightedFocalLoss(nn.Module):
    """Focal Loss with per-class alpha weights."""

    def __init__(self, class_weights, gamma=2.0, reduction='mean'):
        super().__init__()
        self.register_buffer('class_weights', class_weights)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, weight=self.class_weights, reduction='none'
        )
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss


class BalancedCombinedLoss(nn.Module):
    """CombinedLoss compatible wrapper for balanced losses."""

    def __init__(self, loss_fn):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, outputs, targets, triplet_data=None):
        cls_loss = self.loss_fn(outputs['logits'], targets)
        return {'classification': cls_loss, 'total': cls_loss}


# ============================================================
# Weighted Sampler Creation
# ============================================================

def create_weighted_sampler(dataset, indices=None):
    """Create a WeightedRandomSampler for oversampling minority classes."""
    if indices is not None:
        labels = [dataset.samples[i][1] for i in indices]
    else:
        labels = [label for _, label in dataset.samples]

    labels = np.array(labels)
    class_counts = np.bincount(labels)

    # Inverse frequency weights
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    sample_weights = torch.from_numpy(sample_weights).double()

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    return sampler


# ============================================================
# Experiment Configs
# ============================================================

def get_experiment_configs(class_weights_tensor):
    """Define class balancing experiment configurations."""
    return {
        'baseline': {
            'description': 'No balancing (Label Smoothing 0.05)',
            'use_weighted_sampler': False,
            'loss_type': 'label_smoothing',
        },
        'focal_loss': {
            'description': 'Focal Loss (γ=2.0)',
            'use_weighted_sampler': False,
            'loss_type': 'focal',
            'focal_gamma': 2.0,
        },
        'weighted_ce': {
            'description': 'Weighted Cross-Entropy (inverse frequency)',
            'use_weighted_sampler': False,
            'loss_type': 'weighted_ce',
            'class_weights': class_weights_tensor,
        },
        'weighted_sampler': {
            'description': 'Weighted Random Sampler (oversampling)',
            'use_weighted_sampler': True,
            'loss_type': 'label_smoothing',
        },
        'focal_plus_sampler': {
            'description': 'Focal Loss + Weighted Sampler',
            'use_weighted_sampler': True,
            'loss_type': 'focal',
            'focal_gamma': 2.0,
        },
    }


# ============================================================
# Custom Trainer with Configurable Loss
# ============================================================

class BalancedTrainer(Trainer):
    """Trainer that accepts a custom loss function."""

    def __init__(self, custom_criterion=None, **kwargs):
        super().__init__(**kwargs)
        if custom_criterion is not None:
            self.criterion = custom_criterion


# ============================================================
# Experiment Runner
# ============================================================

def run_single_experiment(
    exp_name, exp_config, num_classes, full_dataset,
    train_indices, val_indices, class_weights_tensor, args, device
):
    """Run a single class balancing experiment."""
    print(f"\n{'=' * 70}")
    print(f"  EXPERIMENT: {exp_name}")
    print(f"  {exp_config['description']}")
    print(f"{'=' * 70}")

    # Create model
    model = create_model(num_classes, model_size='base')
    model = model.to(device)

    # Transforms
    train_transform = get_train_transforms((224, 224))
    val_transform = get_val_transforms((224, 224))

    train_subset = Subset(full_dataset, train_indices.tolist())
    val_subset = Subset(full_dataset, val_indices.tolist())

    train_dataset = TransformSubset(train_subset, train_transform)
    val_dataset = TransformSubset(val_subset, val_transform)

    # Create dataloaders
    if exp_config['use_weighted_sampler']:
        sampler = create_weighted_sampler(full_dataset, train_indices)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size,
            sampler=sampler,  # sampler instead of shuffle
            num_workers=args.num_workers, pin_memory=True,
            drop_last=True, persistent_workers=args.num_workers > 0
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size,
            shuffle=True, num_workers=args.num_workers, pin_memory=True,
            drop_last=True, persistent_workers=args.num_workers > 0
        )

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0
    )

    # Create loss function
    loss_type = exp_config['loss_type']
    if loss_type == 'focal':
        gamma = exp_config.get('focal_gamma', 2.0)
        loss_fn = FocalLoss(gamma=gamma)
        criterion = BalancedCombinedLoss(loss_fn)
    elif loss_type == 'weighted_ce':
        weights = exp_config['class_weights'].to(device)
        loss_fn = WeightedCrossEntropyLoss(weights, label_smoothing=0.05)
        criterion = BalancedCombinedLoss(loss_fn)
    elif loss_type == 'label_smoothing':
        criterion = CombinedLoss(num_classes=num_classes, label_smoothing=0.05)
    else:
        criterion = CombinedLoss(num_classes=num_classes)

    # Output
    output_dir = os.path.join(args.output_dir, f'balance_{exp_name}')
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Create trainer with custom loss
    trainer = BalancedTrainer(
        custom_criterion=criterion,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        use_amp=not args.no_amp,
        warmup_epochs=5,
        min_lr=1e-6,
        checkpoint_dir=checkpoint_dir,
        early_stopping_patience=args.patience,
        device=device
    )

    start_time = time.time()
    history = trainer.train()
    train_time = time.time() - start_time

    # Load best and evaluate
    best_path = os.path.join(checkpoint_dir, 'best_model.pth')
    if os.path.exists(best_path):
        trainer.load_checkpoint(best_path)

    y_true, y_pred, y_prob = trainer.evaluate_full()
    metrics = compute_metrics(y_pred, y_true, num_classes)

    # Build results
    results = {
        'experiment': exp_name,
        'description': exp_config['description'],
        'best_val_acc': trainer.best_val_acc,
        'train_time_minutes': train_time / 60,
        'metrics': {},
        'per_class': {},
    }

    for key in ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro',
                'recall_macro', 'kappa', 'mcc', 'balanced_accuracy']:
        if key in metrics:
            results['metrics'][key] = float(metrics[key])

    # Per-class recall and F1 (key for class imbalance analysis)
    for key, val in metrics.items():
        if key.startswith(('f1_label_', 'recall_label_', 'precision_label_')):
            results['per_class'][key] = float(val)

    # Save
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Print key results
    print(f"\n  Overall Accuracy: {trainer.best_val_acc:.2f}%")
    print(f"  F1 Macro: {results['metrics'].get('f1_macro', 0):.4f}")
    print(f"  Balanced Accuracy: {results['metrics'].get('balanced_accuracy', 0):.4f}")
    print(f"  Tumor Recall: {results['per_class'].get('recall_label_label_tumor', 'N/A')}")
    print(f"  Tumor F1: {results['per_class'].get('f1_label_label_tumor', 'N/A')}")

    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Class Imbalance Experiments')
    parser.add_argument('--data_dir', type=str, default='trainingX')
    parser.add_argument('--output_dir', type=str, default='outputs_class_balance')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--no_amp', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--experiments', nargs='+',
                        default=['baseline', 'focal_loss', 'weighted_ce',
                                 'weighted_sampler', 'focal_plus_sampler'])
    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load dataset
    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    full_dataset = MedicalImageDataset(data_dir, transform=None)
    classes = full_dataset.classes
    num_classes = len(classes)

    # Compute class weights
    labels = np.array([label for _, label in full_dataset.samples])
    class_counts = np.bincount(labels, minlength=num_classes)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * num_classes
    class_weights_tensor = torch.FloatTensor(class_weights)

    print(f"\nClass distribution: {dict(zip(classes, class_counts.tolist()))}")
    print(f"Class weights: {dict(zip(classes, class_weights.tolist()))}")

    # Create consistent train/val split (same as other experiments)
    total = len(full_dataset)
    val_size = int(total * 0.2)
    train_size = total - val_size

    g = torch.Generator().manual_seed(args.seed)
    all_indices = torch.randperm(total, generator=g).numpy()
    train_indices = all_indices[:train_size]
    val_indices = all_indices[train_size:]

    os.makedirs(args.output_dir, exist_ok=True)

    # Get experiment configs
    configs = get_experiment_configs(class_weights_tensor)

    all_results = {}
    for exp_name in args.experiments:
        if exp_name not in configs:
            print(f"Unknown experiment: {exp_name}, skipping")
            continue

        results = run_single_experiment(
            exp_name, configs[exp_name], num_classes,
            full_dataset, train_indices, val_indices,
            class_weights_tensor, args, device
        )
        all_results[exp_name] = results

    # Save summary
    summary_path = os.path.join(args.output_dir, 'class_balance_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print comparison table
    print("\n" + "=" * 110)
    print("  CLASS IMBALANCE EXPERIMENT RESULTS")
    print("=" * 110)
    print(f"{'Experiment':<25} {'Acc(%)':>8} {'F1 Mac':>8} {'Bal Acc':>8} "
          f"{'Tumor R':>8} {'Tumor F1':>8} {'Normal F1':>9} {'Stroma F1':>9}")
    print("-" * 110)

    for name, res in all_results.items():
        m = res['metrics']
        pc = res['per_class']
        tumor_r = pc.get('recall_label_label_tumor', pc.get('recall_label_tumor', 0))
        tumor_f1 = pc.get('f1_label_label_tumor', pc.get('f1_label_tumor', 0))
        normal_f1 = pc.get('f1_label_label_normal', pc.get('f1_label_normal', 0))
        stroma_f1 = pc.get('f1_label_label_stroma', pc.get('f1_label_stroma', 0))

        print(f"{name:<25} {res['best_val_acc']:>7.2f}% {m.get('f1_macro',0):>8.4f} "
              f"{m.get('balanced_accuracy',0):>8.4f} "
              f"{tumor_r:>8.4f} {tumor_f1:>8.4f} "
              f"{normal_f1:>9.4f} {stroma_f1:>9.4f}")

    print("=" * 110)
    print(f"\nResults saved to: {summary_path}")


if __name__ == '__main__':
    main()
