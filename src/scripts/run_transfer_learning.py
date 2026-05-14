"""
Transfer Learning with Domain Generalization Analysis
التدريب بنقل التعلم مع تحليل تعميم المجال

This script demonstrates training with three transfer learning techniques
to understand how domain generalization changes with dataset expansion.

Metrics computed:
- ηp: Patch-level accuracy
- ηw: WSI-level accuracy (majority voting)
- ηtot: Combined total accuracy

Usage:
    python run_transfer_learning.py --data_dir /path/to/data --output_dir /path/to/output
"""

import os
import sys
import argparse
import json
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.model_config import ModelConfig
from config.train_config import TrainConfig
from models.full_model import MedicalImageModel
from data.dataset import MedicalImageDataset
from data.transforms import get_train_transforms, get_val_transforms
from training.transfer_learning import (
    TransferLearningTrainer,
    TransferLearningMode,
    DomainGeneralizationAnalyzer
)
from training.metrics import MedicalImageMetrics


def parse_args():
    parser = argparse.ArgumentParser(description='Transfer Learning Training')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Output directory for results')
    parser.add_argument('--num_classes', type=int, default=5,
                        help='Number of classes')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs per technique')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--dataset_ratios', type=str, default='0.1,0.25,0.5,0.75,1.0',
                        help='Dataset size ratios for domain generalization analysis')
    return parser.parse_args()


def create_dataset_subset(dataset, ratio):
    """Create a subset of the dataset with given ratio."""
    n_samples = int(len(dataset) * ratio)
    indices = np.random.choice(len(dataset), n_samples, replace=False)
    return Subset(dataset, indices)


def main():
    args = parse_args()

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"transfer_learning_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Configuration
    model_config = ModelConfig(num_classes=args.num_classes)
    train_config = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr
    )

    # Create full dataset
    train_transforms = get_train_transforms(model_config.input_size)
    val_transforms = get_val_transforms(model_config.input_size)

    full_train_dataset = MedicalImageDataset(
        root_dir=os.path.join(args.data_dir, 'train'),
        transform=train_transforms
    )

    val_dataset = MedicalImageDataset(
        root_dir=os.path.join(args.data_dir, 'val'),
        transform=val_transforms
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Parse dataset ratios
    dataset_ratios = [float(r) for r in args.dataset_ratios.split(',')]

    # Transfer learning modes
    modes = [
        TransferLearningMode.FEATURE_EXTRACTION,
        TransferLearningMode.FINE_TUNING,
        TransferLearningMode.FULL_TRAINING
    ]

    # Results storage
    all_results = {
        'dataset_ratios': dataset_ratios,
        'modes': [m.value for m in modes],
        'results': {}
    }

    print("\n" + "=" * 70)
    print("Transfer Learning with Domain Generalization Analysis")
    print("نقل التعلم مع تحليل تعميم المجال")
    print("=" * 70)

    # Train with each mode and dataset ratio
    for mode in modes:
        mode_name = mode.value
        all_results['results'][mode_name] = {}

        print(f"\n{'=' * 50}")
        print(f"Mode: {mode_name}")
        print(f"{'=' * 50}")

        for ratio in dataset_ratios:
            print(f"\n  Dataset ratio: {ratio * 100:.0f}%")

            # Create subset
            train_subset = create_dataset_subset(full_train_dataset, ratio)
            train_loader = DataLoader(
                train_subset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=4,
                pin_memory=True
            )

            print(f"  Training samples: {len(train_subset)}")

            # Create fresh model
            model = MedicalImageModel(model_config).to(device)

            # Create trainer
            trainer = TransferLearningTrainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                config=train_config,
                device=device,
                num_classes=args.num_classes
            )

            # Setup for mode
            trainer.setup_transfer_learning(mode)

            # Train
            best_metrics = trainer.train(
                epochs=args.epochs,
                save_dir=os.path.join(output_dir, f"{mode_name}_{ratio}")
            )

            # Get accuracy metrics
            accuracy_metrics = trainer.get_accuracy_metrics()

            # Store results
            ratio_key = f"{ratio}"
            all_results['results'][mode_name][ratio_key] = {
                'eta_p': accuracy_metrics.eta_p,
                'eta_w': accuracy_metrics.eta_w,
                'eta_tot': accuracy_metrics.eta_tot,
                'per_class': accuracy_metrics.per_class_accuracy,
                'training_samples': len(train_subset)
            }

            print(f"\n  Results for {mode_name} @ {ratio * 100:.0f}% data:")
            print(f"    ηp (Patch-level):  {accuracy_metrics.eta_p:.4f}")
            print(f"    ηw (WSI-level):    {accuracy_metrics.eta_w:.4f}")
            print(f"    ηtot (Combined):   {accuracy_metrics.eta_tot:.4f}")

    # Domain Generalization Analysis
    print("\n" + "=" * 70)
    print("Domain Generalization Analysis")
    print("تحليل تعميم المجال")
    print("=" * 70)

    analyzer = DomainGeneralizationAnalyzer()

    for mode_name, mode_results in all_results['results'].items():
        print(f"\n  {mode_name}:")

        # Extract eta_tot for each ratio
        eta_tots = []
        for ratio in dataset_ratios:
            eta_tot = mode_results[str(ratio)]['eta_tot']
            eta_tots.append(eta_tot)

        # Compute generalization gap
        generalization_change = eta_tots[-1] - eta_tots[0]
        print(f"    ηtot @ 10% data:  {eta_tots[0]:.4f}")
        print(f"    ηtot @ 100% data: {eta_tots[-1]:.4f}")
        print(f"    Improvement:      {generalization_change:+.4f}")

        # Analysis
        for record in analyzer.records:
            if record.transfer_mode == mode_name:
                gen_gap = analyzer.compute_generalization_gap(
                    source_metrics=MedicalImageMetrics(eta_tot=eta_tots[0]),
                    target_metrics=MedicalImageMetrics(eta_tot=eta_tots[-1])
                )
                print(f"    Generalization Gap: {gen_gap:.4f}")

    # Save results
    results_file = os.path.join(output_dir, 'results.json')
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n\nResults saved to: {results_file}")

    # Print summary table
    print("\n" + "=" * 70)
    print("Summary Table - ηtot for each mode and dataset ratio")
    print("=" * 70)

    # Header
    header = "Mode".ljust(25) + "".join([f"{r*100:.0f}%".center(10) for r in dataset_ratios])
    print(header)
    print("-" * len(header))

    # Data rows
    for mode_name in all_results['results']:
        row = mode_name.ljust(25)
        for ratio in dataset_ratios:
            eta_tot = all_results['results'][mode_name][str(ratio)]['eta_tot']
            row += f"{eta_tot:.4f}".center(10)
        print(row)

    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("اكتمل التحليل!")
    print("=" * 70)


if __name__ == '__main__':
    main()
