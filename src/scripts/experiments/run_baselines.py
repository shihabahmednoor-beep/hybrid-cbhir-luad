#!/usr/bin/env python
"""
Baseline Comparison Script
مقارنة مع خطوط الأساس

Trains baseline models on the SAME dataset (WSSS4LUAD) for fair comparison:
  1. ResNet-50 (standard CNN baseline)
  2. EfficientNet-B0 (efficient architecture)
  3. DenseNet-121 (dense connections)
  4. ConvNeXt V2 Vanilla (backbone only, no CBAM/Fusion/Hybrid Head)
  5. Our Full Model (for comparison)

Usage:
    python scripts/experiments/run_baselines.py --data_dir trainingX --epochs 150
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
import torchvision.models as tv_models

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from data import create_dataloaders
from training import Trainer
from training.metrics import compute_metrics
from models.full_model import create_model


# ============================================================
# Baseline Models
# ============================================================

class BaselineWrapper(nn.Module):
    """
    Wrapper to make torchvision models compatible with our training pipeline.
    Returns dict with 'logits' and 'features' keys.
    """

    def __init__(self, backbone, feature_dim, num_classes, model_name='baseline'):
        super().__init__()
        self.backbone = backbone
        self.model_name = model_name
        self.feature_dim = feature_dim

        # Classification head (same structure as our model)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, x, return_features=False):
        features = self.backbone(x)
        if features.dim() > 2:
            features = nn.functional.adaptive_avg_pool2d(features, 1).flatten(1)
        logits = self.classifier(features)

        return {
            'logits': logits,
            'features': features,
            'global_features': features,
            'attention_map': torch.zeros(x.size(0), 1, 1, 1, device=x.device)
        }

    def get_features(self, x):
        features = self.backbone(x)
        if features.dim() > 2:
            features = nn.functional.adaptive_avg_pool2d(features, 1).flatten(1)
        return features


def create_resnet50(num_classes, pretrained=True):
    """ResNet-50 baseline."""
    weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = tv_models.resnet50(weights=weights)

    # Remove final FC layer, use as feature extractor
    feature_dim = model.fc.in_features  # 2048
    model.fc = nn.Identity()

    return BaselineWrapper(model, feature_dim, num_classes, 'resnet50')


def create_efficientnet_b0(num_classes, pretrained=True):
    """EfficientNet-B0 baseline."""
    weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.efficientnet_b0(weights=weights)

    feature_dim = model.classifier[1].in_features  # 1280
    model.classifier = nn.Identity()

    return BaselineWrapper(model, feature_dim, num_classes, 'efficientnet_b0')


def create_densenet121(num_classes, pretrained=True):
    """DenseNet-121 baseline."""
    weights = tv_models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.densenet121(weights=weights)

    feature_dim = model.classifier.in_features  # 1024
    model.classifier = nn.Identity()

    # DenseNet needs special handling - extract features before classifier
    class DenseNetFeatureExtractor(nn.Module):
        def __init__(self, densenet):
            super().__init__()
            self.features = densenet.features

        def forward(self, x):
            f = self.features(x)
            f = nn.functional.relu(f)
            f = nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
            return f

    backbone = DenseNetFeatureExtractor(model)
    return BaselineWrapper(backbone, feature_dim, num_classes, 'densenet121')


def create_convnext_v2_vanilla(num_classes):
    """
    ConvNeXt V2 backbone only — no CBAM, no Fusion Neck, no Hybrid Head.
    Just backbone + GAP + classifier. This isolates the contribution of
    our proposed components.
    """
    from models.backbone import ConvNeXtV2Backbone

    class VanillaConvNeXtV2(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.backbone = ConvNeXtV2Backbone(
                in_channels=3,
                base_channels=64,
                depths=[2, 2, 6, 2],
                use_attention=False  # No CBAM
            )
            # Use only the last stage features
            last_channels = self.backbone.out_channels[-1]  # 512
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.feature_dim = last_channels

            self.classifier = nn.Sequential(
                nn.Linear(last_channels, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(512, num_classes)
            )

        def forward(self, x, return_features=False):
            features_list = self.backbone(x)
            # Use only the deepest features (stage 4)
            features = self.pool(features_list[-1]).flatten(1)
            logits = self.classifier(features)

            return {
                'logits': logits,
                'features': features,
                'global_features': features,
                'attention_map': torch.zeros(x.size(0), 1, 1, 1, device=x.device)
            }

        def get_features(self, x):
            features_list = self.backbone(x)
            return self.pool(features_list[-1]).flatten(1)

    return VanillaConvNeXtV2(num_classes)


def create_baseline_model(model_name, num_classes):
    """Factory function for baseline models."""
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


# ============================================================
# Experiment Runner
# ============================================================

def run_single_baseline(model_name, num_classes, train_loader, val_loader, args, device):
    """Run a single baseline experiment."""
    print("\n" + "=" * 70)
    print(f"  BASELINE: {model_name}")
    print("=" * 70)

    model = create_baseline_model(model_name, num_classes)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    feature_dim = model.feature_dim
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Feature dim: {feature_dim}")

    output_dir = os.path.join(args.output_dir, f'baseline_{model_name}')
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')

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
        'total_params': total_params,
        'feature_dim': feature_dim,
        'best_val_acc': trainer.best_val_acc,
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
        'per_class_f1': {},
    }

    # Per-class F1
    for key, val in metrics.items():
        if key.startswith('f1_label_'):
            label = key.replace('f1_label_', '')
            results['per_class_f1'][label] = float(val)

    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n  Best Val Acc: {trainer.best_val_acc:.2f}%")
    print(f"  F1 (macro): {results['metrics']['f1_macro']:.4f}")
    print(f"  Time: {train_time/60:.1f} min")

    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Baseline Comparisons')
    parser.add_argument('--data_dir', type=str, default='trainingX')
    parser.add_argument('--output_dir', type=str, default='outputs_baselines')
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
                        help='Models to train')
    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}
    for model_name in args.models:
        # Recreate dataloaders per model to free worker memory between runs
        train_loader, val_loader, classes, num_classes = create_dataloaders(
            train_dir=data_dir,
            batch_size=args.batch_size,
            image_size=(224, 224),
            num_workers=args.num_workers,
            val_split=0.2,
            seed=args.seed
        )

        results = run_single_baseline(
            model_name, num_classes, train_loader, val_loader, args, device
        )
        all_results[model_name] = results

        # Release dataloader workers and free memory before next model
        del train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save summary
    summary_path = os.path.join(args.output_dir, 'baselines_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print table
    print("\n" + "=" * 100)
    print("  BASELINE COMPARISON SUMMARY")
    print("=" * 100)
    print(f"{'Model':<25} {'Params':>10} {'Feat Dim':>10} {'Acc (%)':>10} "
          f"{'F1 Macro':>10} {'F1 Wt':>10} {'Kappa':>10} {'Time':>10}")
    print("-" * 100)

    for name, res in sorted(all_results.items(), key=lambda x: x[1]['best_val_acc'], reverse=True):
        marker = " ★" if name == 'ours_full' else ""
        print(f"{name:<25} {res['total_params']/1e6:>8.2f}M {res['feature_dim']:>10} "
              f"{res['best_val_acc']:>8.2f}% {res['metrics']['f1_macro']:>10.4f} "
              f"{res['metrics']['f1_weighted']:>10.4f} "
              f"{res['metrics']['kappa']:>10.4f} {res['train_time_minutes']:>8.1f}m{marker}")

    print("=" * 100)
    print(f"\nResults saved to: {summary_path}")


if __name__ == '__main__':
    main()
