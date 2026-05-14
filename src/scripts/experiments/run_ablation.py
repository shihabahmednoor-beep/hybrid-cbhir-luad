#!/usr/bin/env python
"""
Ablation Study Script
دراسة الاستئصال - لقياس مساهمة كل مكون في النموذج

Experiments:
  1. Full model (baseline)
  2. Without CBAM attention
  3. Without Adaptive Weighted Fusion (use simple average)
  4. Without Hybrid Head (global features only)
  5. Without Spatial Branch (global + attention only)
  6. Without Attention Branch (global + spatial only)

Usage:
    python scripts/experiments/run_ablation.py --data_dir trainingX --epochs 150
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

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data import create_dataloaders
from training import Trainer
from training.losses import CombinedLoss
from training.metrics import compute_metrics
from models.full_model import MedicalImageModel, create_model


# ============================================================
# Ablation Model Variants
# ============================================================

class AblationModel(MedicalImageModel):
    """
    Modified MedicalImageModel that supports disabling specific components
    for ablation experiments.
    """

    def __init__(
        self,
        num_classes: int,
        disable_cbam: bool = False,
        disable_adaptive_fusion: bool = False,
        disable_spatial_branch: bool = False,
        disable_attention_branch: bool = False,
        global_only: bool = False,
        **kwargs
    ):
        # If disabling CBAM, set use_attention=False
        if disable_cbam:
            kwargs['use_attention'] = False

        # If disabling adaptive fusion, use simple addition (equal weights)
        if disable_adaptive_fusion:
            kwargs['fusion_type'] = 'add'

        # Adjust head dimensions for branch ablation
        if global_only:
            kwargs['spatial_dim'] = 0
            kwargs['attention_dim'] = 0
        elif disable_spatial_branch:
            kwargs['spatial_dim'] = 0
        elif disable_attention_branch:
            kwargs['attention_dim'] = 0

        # Store ablation flags before calling super().__init__
        self._global_only = global_only
        self._disable_spatial = disable_spatial_branch
        self._disable_attention = disable_attention_branch

        # Call parent with modified kwargs
        # We need to handle zero-dim branches specially
        spatial_dim = kwargs.get('spatial_dim', 16384)
        attention_dim = kwargs.get('attention_dim', 64)
        global_dim = kwargs.get('global_dim', 2048)

        # Calculate actual feature dim
        actual_dim = global_dim
        if spatial_dim > 0:
            actual_dim += spatial_dim
        if attention_dim > 0:
            actual_dim += attention_dim

        # Build parent normally first
        if spatial_dim == 0:
            kwargs['spatial_dim'] = 16384  # keep default, we'll skip in forward
        if attention_dim == 0:
            kwargs['attention_dim'] = 64

        super().__init__(num_classes=num_classes, **kwargs)

        # Now rebuild classifier with correct dimension
        if global_only or disable_spatial_branch or disable_attention_branch:
            self.feature_dim = actual_dim
            self.classifier = nn.Sequential(
                nn.Linear(actual_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(512, num_classes)
            )

    def forward(self, x, return_features=False):
        """Forward pass with ablation support."""
        # Backbone
        backbone_features = self.backbone(x)

        # Neck
        neck_features = self.neck(backbone_features)

        # Head
        head_output = self.head(neck_features)

        # Select features based on ablation
        if self._global_only:
            features = head_output['global']
        elif self._disable_spatial:
            features = torch.cat([
                head_output['global'],
                head_output['attention']
            ], dim=1)
        elif self._disable_attention:
            features = torch.cat([
                head_output['global'],
                head_output['spatial']
            ], dim=1)
        else:
            features = head_output['combined']

        # Classifier
        logits = self.classifier(features)

        output = {
            'logits': logits,
            'features': features,
            'global_features': head_output['global'],
            'attention_map': head_output['attention_map']
        }

        return output

    def get_features(self, x):
        output = self.forward(x)
        return output['features']


def create_ablation_model(num_classes, variant='full', model_size='base'):
    """
    Factory function for ablation models.

    Args:
        num_classes: Number of output classes
        variant: One of 'full', 'no_cbam', 'no_fusion', 'global_only',
                 'no_spatial', 'no_attention'
        model_size: Model size config

    Returns:
        AblationModel instance
    """
    configs = {
        'base': {
            'base_channels': 64,
            'depths': [2, 2, 6, 2],
            'neck_channels': 256,
            'global_dim': 2048,
            'spatial_dim': 16384,
            'attention_dim': 64
        }
    }

    config = configs.get(model_size, configs['base'])

    variant_kwargs = {
        'full': {},
        'no_cbam': {'disable_cbam': True},
        'no_fusion': {'disable_adaptive_fusion': True},
        'global_only': {'global_only': True},
        'no_spatial': {'disable_spatial_branch': True},
        'no_attention': {'disable_attention_branch': True},
    }

    if variant not in variant_kwargs:
        raise ValueError(f"Unknown variant: {variant}")

    model = AblationModel(
        num_classes=num_classes,
        **variant_kwargs[variant],
        **config
    )

    return model


# ============================================================
# Ablation Experiment Runner
# ============================================================

def run_single_ablation(
    variant_name: str,
    num_classes: int,
    train_loader,
    val_loader,
    args,
    device
):
    """Run a single ablation experiment."""
    print("\n" + "=" * 70)
    print(f"  ABLATION EXPERIMENT: {variant_name}")
    print("=" * 70)

    # Create model
    model = create_ablation_model(num_classes, variant=variant_name, model_size='base')
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Feature dim: {model.feature_dim}")

    # Output directory
    output_dir = os.path.join(args.output_dir, f'ablation_{variant_name}')
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')

    # Create trainer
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

    # Train
    start_time = time.time()
    history = trainer.train()
    train_time = time.time() - start_time

    # Load best model and evaluate
    best_path = os.path.join(checkpoint_dir, 'best_model.pth')
    if os.path.exists(best_path):
        trainer.load_checkpoint(best_path)

    y_true, y_pred, y_prob = trainer.evaluate_full()
    metrics = compute_metrics(y_pred, y_true, num_classes)

    # Save results
    results = {
        'variant': variant_name,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'feature_dim': model.feature_dim,
        'best_val_acc': trainer.best_val_acc,
        'final_val_acc': history['val_acc'][-1] if history['val_acc'] else 0,
        'train_time_minutes': train_time / 60,
        'epochs_trained': len(history['train_loss']),
        'metrics': {
            'accuracy': float(metrics.get('accuracy', 0)),
            'f1_macro': float(metrics.get('f1_macro', 0)),
            'f1_weighted': float(metrics.get('f1_weighted', 0)),
            'precision_macro': float(metrics.get('precision_macro', 0)),
            'recall_macro': float(metrics.get('recall_macro', 0)),
            'kappa': float(metrics.get('kappa', 0)),
            'mcc': float(metrics.get('mcc', 0)),
        },
        'history': {
            'train_loss': [float(x) for x in history['train_loss']],
            'val_acc': [float(x) for x in history['val_acc']],
        }
    }

    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n  Results saved to: {results_path}")
    print(f"  Best Val Acc: {trainer.best_val_acc:.2f}%")
    print(f"  F1 (macro): {results['metrics']['f1_macro']:.4f}")
    print(f"  Training Time: {train_time/60:.1f} min")

    # Cleanup
    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Ablation Study')
    parser.add_argument('--data_dir', type=str, default='trainingX',
                        help='Path to dataset')
    parser.add_argument('--output_dir', type=str, default='outputs_ablation',
                        help='Output directory')
    parser.add_argument('--epochs', type=int, default=150,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--no_amp', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--variants', nargs='+',
                        default=['full', 'no_cbam', 'no_fusion',
                                 'global_only', 'no_spatial', 'no_attention'],
                        help='Ablation variants to run')
    return parser.parse_args()


def main():
    args = parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Create data loaders (same split for all experiments)
    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    train_loader, val_loader, classes, num_classes = create_dataloaders(
        train_dir=data_dir,
        batch_size=args.batch_size,
        image_size=(224, 224),
        num_workers=args.num_workers,
        val_split=0.2,
        seed=args.seed  # Same seed = same split
    )

    # Output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Run ablation experiments
    all_results = {}
    variant_descriptions = {
        'full': 'Full Model (CBAM + Adaptive Fusion + Hybrid Head)',
        'no_cbam': 'Without CBAM Attention',
        'no_fusion': 'Without Adaptive Fusion (Simple Average)',
        'global_only': 'Global Features Only (No Spatial/Attention)',
        'no_spatial': 'Without Spatial Branch',
        'no_attention': 'Without Attention Branch',
    }

    for variant in args.variants:
        desc = variant_descriptions.get(variant, variant)
        print(f"\n{'#' * 70}")
        print(f"  Starting: {desc}")
        print(f"{'#' * 70}")

        results = run_single_ablation(
            variant_name=variant,
            num_classes=num_classes,
            train_loader=train_loader,
            val_loader=val_loader,
            args=args,
            device=device
        )
        all_results[variant] = results

    # Save combined results
    summary_path = os.path.join(args.output_dir, 'ablation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print summary table
    print("\n" + "=" * 90)
    print("  ABLATION STUDY SUMMARY")
    print("=" * 90)
    print(f"{'Variant':<25} {'Params':>10} {'Feat Dim':>10} {'Acc (%)':>10} "
          f"{'F1 Macro':>10} {'Kappa':>10} {'Time':>10}")
    print("-" * 90)

    full_acc = all_results.get('full', {}).get('best_val_acc', 0)
    for variant, res in all_results.items():
        acc = res['best_val_acc']
        diff = acc - full_acc
        diff_str = f"({diff:+.2f})" if variant != 'full' else "(base)"
        print(f"{variant:<25} {res['total_params']/1e6:>8.2f}M {res['feature_dim']:>10} "
              f"{acc:>8.2f}% {res['metrics']['f1_macro']:>10.4f} "
              f"{res['metrics']['kappa']:>10.4f} {res['train_time_minutes']:>8.1f}m "
              f" {diff_str}")

    print("=" * 90)
    print(f"\nResults saved to: {summary_path}")


if __name__ == '__main__':
    main()
