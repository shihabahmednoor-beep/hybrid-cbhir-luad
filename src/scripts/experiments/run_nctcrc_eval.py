#!/usr/bin/env python
"""
External Validation on NCT-CRC-HE-100K Dataset

Trains and evaluates all models on NCT-CRC-HE-100K (9 tissue classes, 224x224):
  1. ResNet-50
  2. EfficientNet-B0
  3. DenseNet-121
  4. ConvNeXt V2 Vanilla (backbone only)
  5. Our Full Model (proposed)

Dataset: 100K training images + 7K validation images
Classes: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM

Usage:
    python scripts/experiments/run_nctcrc_eval.py --epochs 30
    python scripts/experiments/run_nctcrc_eval.py --epochs 30 --models ours_full resnet50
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import MedicalImageDataset
from data.transforms import get_train_transforms, get_val_transforms
from torch.utils.data import DataLoader
from training import Trainer
from training.metrics import compute_metrics
from models.full_model import create_model

# Import baseline creators from run_baselines
from scripts.experiments.run_baselines import (
    create_resnet50, create_efficientnet_b0,
    create_densenet121, create_convnext_v2_vanilla
)


def create_baseline_model(model_name, num_classes):
    """Factory function for all models."""
    creators = {
        'resnet50': lambda: create_resnet50(num_classes),
        'efficientnet_b0': lambda: create_efficientnet_b0(num_classes),
        'densenet121': lambda: create_densenet121(num_classes),
        'convnext_v2_vanilla': lambda: create_convnext_v2_vanilla(num_classes),
        'ours_full': lambda: create_model(num_classes, model_size='base'),
    }

    if model_name not in creators:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(creators.keys())}")

    return creators[model_name]()


def create_nctcrc_dataloaders(train_dir, val_dir, batch_size=16, num_workers=0):
    """Create train and validation data loaders for NCT-CRC-HE dataset."""
    train_transform = get_train_transforms((224, 224))
    val_transform = get_val_transforms((224, 224))

    train_dataset = MedicalImageDataset(train_dir, transform=train_transform)
    val_dataset = MedicalImageDataset(val_dir, transform=val_transform)

    classes = train_dataset.classes
    num_classes = len(classes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True and torch.cuda.is_available(),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True and torch.cuda.is_available(),
    )

    print(f"\nNCT-CRC-HE DataLoader Summary:")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    print(f"   Classes ({num_classes}): {classes}")
    print(f"   Batch size: {batch_size}")

    return train_loader, val_loader, classes, num_classes


def run_single_model(model_name, num_classes, train_loader, val_loader, args, device):
    """Train and evaluate a single model on NCT-CRC-HE."""
    print(f"\n{'=' * 70}")
    print(f"  NCT-CRC-HE: {model_name}")
    print(f"{'=' * 70}")

    model = create_baseline_model(model_name, num_classes)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.2f}M)")

    output_dir = os.path.join(args.output_dir, f'nctcrc_{model_name}')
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
        warmup_epochs=3,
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

    results = {
        'model': model_name,
        'dataset': 'NCT-CRC-HE-100K',
        'total_params': total_params,
        'best_val_acc': trainer.best_val_acc,
        'train_time_minutes': train_time / 60,
        'epochs_trained': len(history['train_loss']),
        'metrics': {},
        'per_class': {},
    }

    for key in ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro',
                'recall_macro', 'kappa', 'mcc', 'balanced_accuracy']:
        if key in metrics:
            results['metrics'][key] = float(metrics[key])

    for key, val in metrics.items():
        if key.startswith(('f1_', 'recall_', 'precision_')) and 'macro' not in key and 'weighted' not in key:
            results['per_class'][key] = float(val)

    # Save individual results
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n  Accuracy: {trainer.best_val_acc:.2f}%")
    print(f"  F1 Macro: {results['metrics'].get('f1_macro', 0):.4f}")
    print(f"  Training time: {train_time/60:.1f} min")

    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return results


def parse_args():
    parser = argparse.ArgumentParser(description='NCT-CRC-HE External Validation')
    parser.add_argument('--train_dir', type=str,
                        default=os.path.join('data', 'NCT-CRC-HE', 'NCT-CRC-HE-100K'))
    parser.add_argument('--val_dir', type=str,
                        default=os.path.join('data', 'NCT-CRC-HE', 'CRC-VAL-HE-7K'))
    parser.add_argument('--output_dir', type=str, default='outputs_nctcrc')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--no_amp', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--models', nargs='+',
                        default=['resnet50', 'efficientnet_b0', 'densenet121',
                                 'convnext_v2_vanilla', 'ours_full'],
                        help='Models to train and evaluate')
    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_dir = os.path.join(PROJECT_ROOT, args.train_dir)
    val_dir = os.path.join(PROJECT_ROOT, args.val_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}
    for model_name in args.models:
        # Recreate dataloaders per model to free memory
        train_loader, val_loader, classes, num_classes = create_nctcrc_dataloaders(
            train_dir=train_dir,
            val_dir=val_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )

        results = run_single_model(
            model_name, num_classes, train_loader, val_loader, args, device
        )
        all_results[model_name] = results

        # Free memory
        del train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save summary
    summary_path = os.path.join(args.output_dir, 'nctcrc_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print comparison table
    print(f"\n{'=' * 100}")
    print(f"  NCT-CRC-HE-100K - EXTERNAL VALIDATION RESULTS")
    print(f"{'=' * 100}")
    print(f"{'Model':<25} {'Params':>10} {'Acc (%)':>10} "
          f"{'F1 Macro':>10} {'F1 Wt':>10} {'Time':>10}")
    print("-" * 100)

    for name, res in sorted(all_results.items(),
                            key=lambda x: x[1]['best_val_acc'], reverse=True):
        marker = " *" if name == 'ours_full' else ""
        print(f"{name:<25} {res['total_params']/1e6:>8.2f}M "
              f"{res['best_val_acc']:>8.2f}% {res['metrics']['f1_macro']:>10.4f} "
              f"{res['metrics']['f1_weighted']:>10.4f} "
              f"{res['train_time_minutes']:>8.1f}m{marker}")

    print("=" * 100)
    print(f"* = Our proposed method")
    print(f"\nResults saved to: {summary_path}")


if __name__ == '__main__':
    main()
