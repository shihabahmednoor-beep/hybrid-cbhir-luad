#!/usr/bin/env python
"""
External Validation on Kimia Patch24C Dataset

Trains and evaluates all models on Kimia Patch24C for external generalization proof:
  1. ResNet-50
  2. EfficientNet-B0
  3. DenseNet-121
  4. ConvNeXt V2 Vanilla (backbone only)
  5. Our Full Model (proposed)

Usage:
    python scripts/experiments/run_kimia_eval.py --epochs 150
    python scripts/experiments/run_kimia_eval.py --epochs 150 --models ours_full resnet50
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

from data.dataloader import create_kimia_dataloaders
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


def run_single_model(model_name, num_classes, train_loader, val_loader, args, device):
    """Train and evaluate a single model on Kimia Patch24C."""
    print(f"\n{'=' * 70}")
    print(f"  KIMIA PATCH24C: {model_name}")
    print(f"{'=' * 70}")

    model = create_baseline_model(model_name, num_classes)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    feature_dim = getattr(model, 'feature_dim', 'N/A')
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.2f}M)")

    output_dir = os.path.join(args.output_dir, f'kimia_{model_name}')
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

    # Load best and evaluate
    best_path = os.path.join(checkpoint_dir, 'best_model.pth')
    if os.path.exists(best_path):
        trainer.load_checkpoint(best_path)

    y_true, y_pred, y_prob = trainer.evaluate_full()
    metrics = compute_metrics(y_pred, y_true, num_classes)

    results = {
        'model': model_name,
        'dataset': 'Kimia_Patch24C',
        'total_params': total_params,
        'feature_dim': feature_dim if isinstance(feature_dim, int) else 0,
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
    print(f"  Kappa: {results['metrics'].get('kappa', 0):.4f}")
    print(f"  Training time: {train_time/60:.1f} min")

    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Kimia Patch24C External Validation')
    parser.add_argument('--data_dir', type=str,
                        default=os.path.join('data', 'Kimia Patch24C'))
    parser.add_argument('--output_dir', type=str, default='outputs_kimia')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=2)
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

    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}
    for model_name in args.models:
        # Recreate dataloaders per model to free worker memory
        train_loader, val_loader, classes, num_classes = create_kimia_dataloaders(
            data_dir=data_dir,
            batch_size=args.batch_size,
            image_size=(224, 224),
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
    summary_path = os.path.join(args.output_dir, 'kimia_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print comparison table
    print(f"\n{'=' * 100}")
    print(f"  KIMIA PATCH24C - EXTERNAL VALIDATION RESULTS")
    print(f"{'=' * 100}")
    print(f"{'Model':<25} {'Params':>10} {'Acc (%)':>10} "
          f"{'F1 Macro':>10} {'F1 Wt':>10} {'Kappa':>10} {'Time':>10}")
    print("-" * 100)

    for name, res in sorted(all_results.items(),
                            key=lambda x: x[1]['best_val_acc'], reverse=True):
        marker = " *" if name == 'ours_full' else ""
        print(f"{name:<25} {res['total_params']/1e6:>8.2f}M "
              f"{res['best_val_acc']:>8.2f}% {res['metrics']['f1_macro']:>10.4f} "
              f"{res['metrics']['f1_weighted']:>10.4f} "
              f"{res['metrics']['kappa']:>10.4f} {res['train_time_minutes']:>8.1f}m{marker}")

    print("=" * 100)
    print(f"* = Our proposed method")
    print(f"\nResults saved to: {summary_path}")


if __name__ == '__main__':
    main()
