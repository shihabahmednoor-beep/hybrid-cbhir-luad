#!/usr/bin/env python
"""
Training Script
سكريبت التدريب

Usage:
    python scripts/train.py --data_dir path/to/data --epochs 50
"""

import os
import sys
import argparse
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import MedicalImageModel
from data import create_dataloaders
from training import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description='Train Medical Image Model')

    # Data
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to training data directory')
    parser.add_argument('--val_dir', type=str, default=None,
                        help='Path to validation data (optional)')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Output directory for checkpoints')

    # Training
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')

    # Model
    parser.add_argument('--model_size', type=str, default='base',
                        choices=['tiny', 'small', 'base', 'large'],
                        help='Model size')
    parser.add_argument('--image_size', type=int, default=224,
                        help='Input image size')

    # Hardware
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--no_amp', action='store_true',
                        help='Disable automatic mixed precision')

    # Other
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')

    return parser.parse_args()


def main():
    args = parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Create data loaders
    print(f"\nLoading data from: {args.data_dir}")
    train_loader, val_loader, classes, num_classes = create_dataloaders(
        train_dir=args.data_dir,
        val_dir=args.val_dir,
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
        num_workers=args.num_workers,
        val_split=0.2
    )

    # Create model
    print(f"\nCreating {args.model_size} model with {num_classes} classes...")
    from models.full_model import create_model
    model = create_model(num_classes, model_size=args.model_size)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")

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
        checkpoint_dir=os.path.join(args.output_dir, 'checkpoints'),
        device=device
    )

    # Resume if specified
    if args.resume:
        print(f"\nResuming from: {args.resume}")
        epoch, val_acc = trainer.load_checkpoint(args.resume)
        print(f"Resumed from epoch {epoch} with val_acc {val_acc:.2f}%")

    # Train
    history = trainer.train()

    # Save final model
    final_path = os.path.join(args.output_dir, 'final_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': classes,
        'num_classes': num_classes,
        'model_size': args.model_size,
        'history': history
    }, final_path)
    print(f"\nFinal model saved to: {final_path}")

    # Plot history
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history['train_loss'], label='Train')
        axes[0].plot(history['val_loss'], label='Val')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss')
        axes[0].legend()

        axes[1].plot(history['train_acc'], label='Train')
        axes[1].plot(history['val_acc'], label='Val')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Accuracy')
        axes[1].legend()

        plt.tight_layout()
        plot_path = os.path.join(args.output_dir, 'training_history.png')
        plt.savefig(plot_path, dpi=150)
        print(f"Training plot saved to: {plot_path}")
    except Exception as e:
        print(f"Could not save plot: {e}")


if __name__ == '__main__':
    main()
