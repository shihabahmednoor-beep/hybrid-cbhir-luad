"""
Optimized Trainer for Maximum Accuracy
مدرب محسن للحصول على أعلى دقة (99%+)
"""

import os
import gc
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import numpy as np

from .optimizations import (
    MixUp, CutMix, CutOut,
    CombinedAdvancedLoss, FocalLoss, LabelSmoothingLoss,
    WarmupCosineScheduler,
    compute_class_weights, create_balanced_sampler,
    TestTimeAugmentation,
    GradientAccumulator,
    EMAModel
)
from .metrics import MetricTracker


class OptimizedTrainer:
    """
    Optimized Trainer with all accuracy-boosting techniques.

    التقنيات المستخدمة:
    1. MixUp + CutMix (Data Augmentation)
    2. Focal Loss + Label Smoothing + Center Loss
    3. Warmup + Cosine Annealing (LR Schedule)
    4. Gradient Accumulation (للذاكرة المحدودة)
    5. EMA (Exponential Moving Average)
    6. Class Balancing
    7. Test Time Augmentation
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_classes: int,
        # Training params
        num_epochs: int = 100,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.05,
        # Optimization techniques
        use_mixup: bool = True,
        mixup_alpha: float = 0.4,
        use_cutmix: bool = True,
        cutmix_alpha: float = 1.0,
        mixup_prob: float = 0.5,  # Probability of using MixUp vs CutMix
        use_cutout: bool = True,
        cutout_length: int = 16,
        # Loss params
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
        center_loss_weight: float = 0.01,
        # LR Schedule
        warmup_epochs: int = 10,
        min_lr: float = 1e-6,
        # Advanced
        use_amp: bool = True,
        gradient_accumulation: int = 1,
        use_ema: bool = True,
        ema_decay: float = 0.9999,
        # TTA
        use_tta: bool = True,
        tta_augments: int = 5,
        # Checkpointing
        checkpoint_dir: str = 'checkpoints',
        save_frequency: int = 5,
        # Early stopping
        early_stopping_patience: int = 20,
        # Device
        device: Optional[torch.device] = None,
        # Class weights
        class_weights: Optional[torch.Tensor] = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.num_epochs = num_epochs

        # Device
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)

        # Data augmentation
        self.use_mixup = use_mixup
        self.use_cutmix = use_cutmix
        self.mixup_prob = mixup_prob
        self.mixup = MixUp(mixup_alpha) if use_mixup else None
        self.cutmix = CutMix(cutmix_alpha) if use_cutmix else None
        self.cutout = CutOut(length=cutout_length) if use_cutout else None

        # Loss function
        feature_dim = getattr(model, 'feature_dim', 512)
        self.criterion = CombinedAdvancedLoss(
            num_classes=num_classes,
            feature_dim=feature_dim,
            focal_gamma=focal_gamma,
            label_smoothing=label_smoothing,
            center_weight=center_loss_weight,
            class_weights=class_weights
        )

        # Optimizer with weight decay
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )

        # Learning rate scheduler
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_epochs=warmup_epochs,
            total_epochs=num_epochs,
            min_lr=min_lr
        )

        # Mixed precision
        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler = GradScaler('cuda') if self.use_amp else None

        # Gradient accumulation
        self.gradient_accumulation = gradient_accumulation
        self.grad_accumulator = GradientAccumulator(gradient_accumulation)

        # EMA
        self.use_ema = use_ema
        self.ema = EMAModel(model, decay=ema_decay) if use_ema else None

        # TTA
        self.use_tta = use_tta
        self.tta_augments = tta_augments
        self.tta = TestTimeAugmentation(model, self.device) if use_tta else None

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

    def _apply_augmentation(
        self,
        images: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]:
        """Apply MixUp or CutMix augmentation."""
        if not (self.use_mixup or self.use_cutmix):
            return images, labels, None, 1.0

        # Randomly choose between MixUp and CutMix
        if self.use_mixup and self.use_cutmix:
            if np.random.random() < self.mixup_prob:
                return self.mixup(images, labels)
            else:
                return self.cutmix(images, labels)
        elif self.use_mixup:
            return self.mixup(images, labels)
        else:
            return self.cutmix(images, labels)

    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch with all optimizations."""
        self.model.train()
        tracker = MetricTracker(self.num_classes)

        pbar = tqdm(self.train_loader, desc='Training', leave=False)

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Apply CutOut
            if self.cutout is not None:
                images = self.cutout(images)

            # Apply MixUp/CutMix (30% chance - balanced with other augmentations)
            use_mix = (self.use_mixup or self.use_cutmix) and np.random.random() < 0.3
            if use_mix:
                images, labels_a, labels_b, lam = self._apply_augmentation(images, labels)
            else:
                labels_a, labels_b, lam = labels, None, 1.0

            # Forward pass
            if self.use_amp:
                with autocast('cuda'):
                    outputs = self.model(images)
                    losses = self.criterion(
                        outputs, labels_a,
                        use_mixup=use_mix,
                        targets_b=labels_b,
                        lam=lam
                    )
                    loss = losses['total'] / self.gradient_accumulation

                self.scaler.scale(loss).backward()

                if self.grad_accumulator.should_step():
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                    # Update EMA
                    if self.ema is not None:
                        self.ema.update()
            else:
                outputs = self.model(images)
                losses = self.criterion(
                    outputs, labels_a,
                    use_mixup=use_mix,
                    targets_b=labels_b,
                    lam=lam
                )
                loss = losses['total'] / self.gradient_accumulation

                loss.backward()

                if self.grad_accumulator.should_step():
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                    if self.ema is not None:
                        self.ema.update()

            # Track metrics (use original labels for accuracy)
            with torch.no_grad():
                tracker.update(
                    losses['total'].item() * self.gradient_accumulation,
                    outputs['logits'],
                    labels
                )

            pbar.set_postfix({
                'loss': f'{tracker.loss/max(tracker.total, 1):.4f}',
                'acc': f'{100*tracker.correct/max(tracker.total, 1):.2f}%'
            })

        self.grad_accumulator.reset()
        metrics = tracker.get_metrics()
        return metrics['loss'], metrics['accuracy']

    @torch.no_grad()
    def validate(self, use_tta: bool = False) -> Tuple[float, float]:
        """Validate the model."""
        self.model.eval()

        # Apply EMA weights for validation
        if self.ema is not None:
            self.ema.apply_shadow()

        tracker = MetricTracker(self.num_classes)

        pbar = tqdm(self.val_loader, desc='Validating', leave=False)
        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if use_tta and self.tta is not None:
                # Test Time Augmentation
                probs = self.tta.predict(images, self.tta_augments)
                preds = probs.argmax(dim=-1)
                loss = torch.tensor(0.0)  # TTA doesn't compute loss easily
            else:
                if self.use_amp:
                    with autocast('cuda'):
                        outputs = self.model(images)
                        losses = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    losses = self.criterion(outputs, labels)

                loss = losses['total']
                preds = outputs['logits']

            tracker.update(loss.item() if torch.is_tensor(loss) else loss, preds, labels)

            pbar.set_postfix({
                'loss': f'{tracker.loss/max(tracker.total, 1):.4f}',
                'acc': f'{100*tracker.correct/max(tracker.total, 1):.2f}%'
            })

        # Restore original weights
        if self.ema is not None:
            self.ema.restore()

        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        metrics = tracker.get_metrics()
        return metrics['loss'], metrics['accuracy']

    def train(self) -> Dict[str, List[float]]:
        """Full training loop with all optimizations."""
        print("=" * 60)
        print("OPTIMIZED TRAINING FOR MAXIMUM ACCURACY")
        print("=" * 60)
        print(f"Device: {self.device}")
        print(f"Epochs: {self.num_epochs}")
        print(f"MixUp: {self.use_mixup}, CutMix: {self.use_cutmix}")
        print(f"Label Smoothing: 0.1, Focal Loss: gamma=2.0")
        print(f"EMA: {self.use_ema}, TTA: {self.use_tta}")
        print(f"Gradient Accumulation: {self.gradient_accumulation}")
        print(f"AMP: {self.use_amp}")
        print("=" * 60)

        # Clear memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        start_time = time.time()

        for epoch in range(self.num_epochs):
            epoch_start = time.time()

            # Update learning rate
            current_lr = self.scheduler.step(epoch)
            self.history['learning_rate'].append(current_lr)

            print(f"\nEpoch {epoch+1}/{self.num_epochs} (LR: {current_lr:.6f})")
            print("-" * 40)

            # Train
            train_loss, train_acc = self.train_epoch()

            # Validate (with TTA in last epochs for best accuracy)
            use_tta = self.use_tta and epoch >= self.num_epochs - 5
            val_loss, val_acc = self.validate(use_tta=use_tta)

            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # Print results
            epoch_time = time.time() - epoch_start
            print(f"\nResults ({epoch_time:.1f}s):")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.patience_counter = 0
                self.save_checkpoint('best_model.pth', epoch, val_acc)
                print(f"  [NEW BEST] Val Acc: {val_acc:.2f}%")
            else:
                self.patience_counter += 1

            # Save periodic checkpoint
            if (epoch + 1) % self.save_frequency == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth', epoch, val_acc)

            # Early stopping
            if self.patience_counter >= self.early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        total_time = time.time() - start_time
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED!")
        print("=" * 60)
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Best Val Acc: {self.best_val_acc:.2f}%")
        print("=" * 60)

        return self.history

    def save_checkpoint(self, filename: str, epoch: int, val_acc: float):
        """Save model checkpoint."""
        # Save EMA weights if available
        if self.ema is not None:
            self.ema.apply_shadow()

        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': val_acc,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }, path)

        if self.ema is not None:
            self.ema.restore()

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_acc = checkpoint.get('best_val_acc', 0)
        self.history = checkpoint.get('history', self.history)
        return checkpoint['epoch'], checkpoint['val_acc']

    def final_evaluation(self) -> float:
        """Final evaluation with TTA for best accuracy."""
        print("\nFinal Evaluation with TTA...")
        _, val_acc = self.validate(use_tta=True)
        print(f"Final Accuracy with TTA: {val_acc:.2f}%")
        return val_acc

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

        # Apply EMA weights for evaluation
        if self.ema is not None:
            self.ema.apply_shadow()

        all_targets = []
        all_preds = []
        all_probs = []

        pbar = tqdm(self.val_loader, desc='Full Evaluation', leave=False)
        for images, labels in pbar:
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

        # Restore original weights
        if self.ema is not None:
            self.ema.restore()

        y_true = np.hstack(all_targets)
        y_pred = np.hstack(all_preds)
        y_prob = np.vstack(all_probs)

        print(f"  Evaluation complete: {len(y_true)} samples")
        return y_true, y_pred, y_prob
