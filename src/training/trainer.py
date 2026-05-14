"""
Trainer Class
فئة المدرب
"""

import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import time
import numpy as np

from .losses import CombinedLoss
from .metrics import MetricTracker, compute_metrics


class Trainer:
    """
    Trainer for Medical Image Analysis Model

    Features:
    - Mixed precision training (AMP)
    - Learning rate scheduling
    - Early stopping
    - Checkpointing
    - Logging
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_classes: int,
        # Training params
        num_epochs: int = 50,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        # Advanced
        use_amp: bool = True,
        label_smoothing: float = 0.1,
        # Scheduler
        scheduler_type: str = 'cosine',
        warmup_epochs: int = 5,
        min_lr: float = 1e-6,
        # Checkpointing
        checkpoint_dir: str = 'checkpoints',
        save_frequency: int = 5,
        # Early stopping
        early_stopping_patience: int = 10,
        # Device
        device: Optional[torch.device] = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.num_epochs = num_epochs

        # Device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        self.model = self.model.to(self.device)

        # Loss function
        self.criterion = CombinedLoss(
            num_classes=num_classes,
            label_smoothing=label_smoothing
        )

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Scheduler
        self.scheduler = self._create_scheduler(scheduler_type, warmup_epochs, min_lr)

        # Mixed precision
        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler = GradScaler('cuda') if self.use_amp else None

        # Checkpointing
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.save_frequency = save_frequency

        # Early stopping
        self.early_stopping_patience = early_stopping_patience
        self.best_val_acc = 0.0
        self.patience_counter = 0

        # History
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rate': []
        }

    def _create_scheduler(
        self,
        scheduler_type: str,
        warmup_epochs: int,
        min_lr: float
    ):
        """Create learning rate scheduler."""
        if scheduler_type == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.num_epochs - warmup_epochs,
                eta_min=min_lr
            )
        elif scheduler_type == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=10,
                gamma=0.1
            )
        elif scheduler_type == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5
            )
        else:
            return None

    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        tracker = MetricTracker()

        # Don't wrap DataLoader with tqdm — prevents PyGen_Finalize CUDA crash
        num_batches = len(self.train_loader)
        pbar = tqdm(total=num_batches, desc='Training', leave=False)

        for images, labels in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp:
                with autocast('cuda'):
                    outputs = self.model(images)
                    losses = self.criterion(outputs, labels)
                    loss = losses['total']

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                losses = self.criterion(outputs, labels)
                loss = losses['total']

                loss.backward()
                self.optimizer.step()

            tracker.update(loss.item(), outputs['logits'].detach(), labels)

            # Free CUDA tensors immediately
            del outputs, losses, loss

            pbar.update(1)
            pbar.set_postfix({
                'loss': f'{tracker.loss/tracker.total:.4f}',
                'acc': f'{tracker.correct/tracker.total*100:.2f}%'
            })

        pbar.close()
        metrics = tracker.get_metrics()
        return metrics['loss'], metrics['accuracy']

    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        tracker = MetricTracker()

        # Don't wrap DataLoader with tqdm — prevents PyGen_Finalize CUDA crash
        num_batches = len(self.val_loader)
        pbar = tqdm(total=num_batches, desc='Validating', leave=False)

        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if self.use_amp:
                with autocast('cuda'):
                    outputs = self.model(images)
                    losses = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                losses = self.criterion(outputs, labels)

            tracker.update(losses['total'].item(), outputs['logits'].detach(), labels)

            # Free CUDA tensors immediately
            del outputs, losses

            pbar.update(1)

        pbar.close()

        # Clear cache after validation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        metrics = tracker.get_metrics()
        return metrics['loss'], metrics['accuracy']

    def train(self, resume_from: str = None) -> Dict[str, List[float]]:
        """
        Full training loop with resume support.
        استئناف التدريب من آخر نقطة حفظ

        Args:
            resume_from: Path to checkpoint file to resume from.
                         If None, starts from scratch.
        """
        start_epoch = 0

        # ── Resume from checkpoint ──
        if resume_from and os.path.exists(resume_from):
            print("=" * 60)
            print("  RESUMING TRAINING")
            print("=" * 60)
            last_epoch, last_acc = self.load_checkpoint(resume_from)
            start_epoch = last_epoch + 1
            print(f"  Resumed from epoch {last_epoch}, will continue from epoch {last_epoch + 1}")
            print(f"  Best Val Acc so far: {self.best_val_acc:.2f}%")
            print(f"  History length: {len(self.history['train_loss'])} epochs")
            print("=" * 60)
        else:
            print("=" * 60)
            print("  STARTING TRAINING")
            print("=" * 60)

        print(f"  Device: {self.device}")
        print(f"  Epochs: {start_epoch + 1} -> {self.num_epochs}")
        print(f"  AMP: {self.use_amp}")
        if torch.cuda.is_available():
            mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  GPU Memory: {mem_gb:.1f} GB")
        print("=" * 60)

        # Clear memory before training
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        # Disable automatic GC during training to prevent CUDA crash on Windows
        # (GC can free CUDA tensors at unsafe times, causing c10_cuda_check_implementation crash)
        gc.disable()

        start_time = time.time()

        try:
            for epoch in range(start_epoch, self.num_epochs):
                epoch_start = time.time()
                print(f"\nEpoch {epoch+1}/{self.num_epochs}")
                print("-" * 40)

                # Train
                train_loss, train_acc = self.train_epoch()

                # Validate
                val_loss, val_acc = self.validate()

                # Update scheduler
                if self.scheduler is not None:
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_acc)
                    else:
                        self.scheduler.step()

                # Get current LR
                current_lr = self.optimizer.param_groups[0]['lr']

                # Save history
                self.history['train_loss'].append(train_loss)
                self.history['train_acc'].append(train_acc)
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
                self.history['learning_rate'].append(current_lr)

                # Print summary
                epoch_time = time.time() - epoch_start
                print(f"\nResults (took {epoch_time:.1f}s):")
                print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
                print(f"   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
                print(f"   LR: {current_lr:.6f}")

                # Save best model
                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                    self.patience_counter = 0
                    self.save_checkpoint('best_model.pth', epoch, val_acc)
                    print(f"   >> New best model! (Val Acc: {val_acc:.2f}%)")
                else:
                    self.patience_counter += 1

                # Periodic checkpoints disabled to save disk space.
                # Only best_model.pth is saved (above) for early-stopping recovery.

                # Safe manual GC between epochs (CUDA synchronized)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                gc.collect()

                # Early stopping
                if self.patience_counter >= self.early_stopping_patience:
                    print(f"\n[STOP] Early stopping at epoch {epoch+1}")
                    break

        finally:
            # Re-enable automatic GC
            gc.enable()
            gc.collect()

        total_time = time.time() - start_time
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED!")
        print("=" * 60)
        print(f"   Total time: {total_time/60:.1f} minutes")
        print(f"   Best Val Acc: {self.best_val_acc:.2f}%")
        print("=" * 60)

        return self.history

    def save_checkpoint(self, filename: str, epoch: int, val_acc: float):
        """Save model checkpoint."""
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'val_acc': val_acc,
            'best_val_acc': self.best_val_acc,
            'patience_counter': self.patience_counter,
            'history': self.history
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if self.scaler and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.history = checkpoint.get('history', self.history)
        self.best_val_acc = checkpoint.get('best_val_acc', checkpoint.get('val_acc', 0.0))
        self.patience_counter = checkpoint.get('patience_counter', 0)
        return checkpoint.get('epoch', 0), checkpoint.get('val_acc', 0.0)

    @torch.no_grad()
    def evaluate_full(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run full evaluation on validation set.
        تقييم كامل على بيانات التحقق

        Returns:
            y_true: Ground truth labels (N,)
            y_pred: Predicted class labels (N,)
            y_prob: Prediction probabilities (N, num_classes)
        """
        self.model.eval()
        all_targets = []
        all_preds = []
        all_probs = []

        # Don't wrap DataLoader with tqdm — prevents PyGen_Finalize CUDA crash
        num_batches = len(self.val_loader)
        pbar = tqdm(total=num_batches, desc='Full Evaluation', leave=False)

        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)

            if self.use_amp:
                with autocast('cuda'):
                    outputs = self.model(images)
            else:
                outputs = self.model(images)

            logits = outputs['logits']
            probs = torch.softmax(logits, dim=1)

            all_targets.append(labels.numpy())
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_probs.append(probs.cpu().numpy())

            # Free CUDA tensors immediately
            del outputs, logits, probs

            pbar.update(1)

        pbar.close()

        y_true = np.hstack(all_targets)
        y_pred = np.hstack(all_preds)
        y_prob = np.vstack(all_probs)

        print(f"  Evaluation complete: {len(y_true)} samples")
        return y_true, y_pred, y_prob
