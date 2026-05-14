"""
Training Optimizations for Higher Accuracy
تحسينات التدريب لدقة أعلى (99%+)

Techniques included:
1. Advanced Data Augmentation (MixUp, CutMix, RandAugment)
2. Improved Loss Functions (Focal Loss, Label Smoothing, Center Loss)
3. Better Regularization (DropBlock, Stochastic Depth)
4. Learning Rate Scheduling (Warmup + Cosine Annealing)
5. Class Balancing (Weighted Sampling, Class Weights)
6. Test Time Augmentation (TTA)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
from typing import Dict, List, Optional, Tuple
import random


# ============================================
# 1. ADVANCED DATA AUGMENTATION
# ============================================

class MixUp:
    """
    MixUp augmentation - مزج الصور والتسميات
    يحسن التعميم ويقلل overfitting
    """
    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Args:
            images: (B, C, H, W)
            labels: (B,)

        Returns:
            mixed_images, labels_a, labels_b, lambda
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0

        batch_size = images.size(0)
        index = torch.randperm(batch_size).to(images.device)

        mixed_images = lam * images + (1 - lam) * images[index]
        labels_a, labels_b = labels, labels[index]

        return mixed_images, labels_a, labels_b, lam


class CutMix:
    """
    CutMix augmentation - قص ولصق مناطق من صور مختلفة
    أفضل من MixUp للصور الطبية
    """
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def _rand_bbox(self, size, lam):
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        lam = np.random.beta(self.alpha, self.alpha)
        batch_size = images.size(0)
        index = torch.randperm(batch_size).to(images.device)

        bbx1, bby1, bbx2, bby2 = self._rand_bbox(images.size(), lam)

        images[:, :, bbx1:bbx2, bby1:bby2] = images[index, :, bbx1:bbx2, bby1:bby2]

        # Adjust lambda based on actual area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))

        return images, labels, labels[index], lam


class CutOut:
    """
    CutOut augmentation - إخفاء مناطق عشوائية
    يجبر النموذج على التعلم من ميزات متعددة
    """
    def __init__(self, n_holes: int = 1, length: int = 16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        h = images.size(2)
        w = images.size(3)

        mask = torch.ones_like(images)

        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[:, :, y1:y2, x1:x2] = 0.

        return images * mask


# ============================================
# 2. IMPROVED LOSS FUNCTIONS
# ============================================

class FocalLoss(nn.Module):
    """
    Focal Loss - يركز على العينات الصعبة
    مفيد جداً للفئات غير المتوازنة
    """
    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing - يقلل الثقة الزائدة ويحسن التعميم
    """
    def __init__(self, num_classes: int, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs, dim=-1)

        # Create smoothed labels
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), self.confidence)

        return (-true_dist * log_probs).sum(dim=-1).mean()


class CenterLoss(nn.Module):
    """
    Center Loss - يجعل الميزات من نفس الفئة أقرب لبعضها
    يحسن التمييز بين الفئات
    """
    def __init__(self, num_classes: int, feature_dim: int):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.centers = nn.Parameter(torch.randn(num_classes, feature_dim))

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        batch_size = features.size(0)

        # Ensure targets are on CPU for indexing, then move result to correct device
        # Or move centers to the same device as features
        device = features.device

        # Move centers to the same device if needed
        if self.centers.device != device:
            self.centers.data = self.centers.data.to(device)

        # Get centers for each sample in batch
        centers_batch = self.centers[targets.to(device)]

        loss = (features - centers_batch).pow(2).sum() / 2.0 / batch_size
        return loss


class CombinedAdvancedLoss(nn.Module):
    """
    Combined Loss مع جميع التحسينات
    """
    def __init__(
        self,
        num_classes: int,
        feature_dim: int = 512,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
        center_weight: float = 0.01,
        class_weights: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.focal_loss = FocalLoss(gamma=focal_gamma)
        self.label_smoothing = LabelSmoothingLoss(num_classes, label_smoothing)
        self.center_loss = CenterLoss(num_classes, feature_dim)
        self.center_weight = center_weight
        self.class_weights = class_weights

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        use_mixup: bool = False,
        targets_b: Optional[torch.Tensor] = None,
        lam: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        logits = outputs['logits']
        features = outputs.get('features', outputs.get('global_features'))

        # Classification loss
        if use_mixup and targets_b is not None:
            # MixUp/CutMix loss
            ce_loss = lam * F.cross_entropy(logits, targets) + \
                      (1 - lam) * F.cross_entropy(logits, targets_b)
        else:
            ce_loss = self.label_smoothing(logits, targets)

        # Focal loss component
        focal = self.focal_loss(logits, targets)

        # Center loss (if features available)
        if features is not None:
            center = self.center_loss(features, targets)
        else:
            center = torch.tensor(0.0, device=logits.device)

        # Total loss
        total = 0.5 * ce_loss + 0.3 * focal + self.center_weight * center

        return {
            'total': total,
            'ce': ce_loss,
            'focal': focal,
            'center': center
        }


# ============================================
# 3. LEARNING RATE SCHEDULING
# ============================================

class WarmupCosineScheduler:
    """
    Warmup + Cosine Annealing scheduler
    أفضل جدول لـ learning rate
    """
    def __init__(
        self,
        optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-6,
        warmup_lr: float = 1e-7
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.warmup_lr = warmup_lr
        self.base_lr = optimizer.param_groups[0]['lr']

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.warmup_lr + (self.base_lr - self.warmup_lr) * epoch / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        return lr


# ============================================
# 4. CLASS BALANCING
# ============================================

def compute_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    """
    Compute class weights for imbalanced datasets
    """
    class_counts = np.bincount(labels, minlength=num_classes)
    total = len(labels)

    # Inverse frequency weighting
    weights = total / (num_classes * class_counts + 1e-6)

    # Normalize
    weights = weights / weights.sum() * num_classes

    return torch.FloatTensor(weights)


def create_balanced_sampler(
    labels: List[int],
    num_classes: int
) -> WeightedRandomSampler:
    """
    Create weighted sampler for balanced training
    """
    class_counts = np.bincount(labels, minlength=num_classes)
    weights_per_class = 1.0 / (class_counts + 1e-6)

    sample_weights = [weights_per_class[label] for label in labels]

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True
    )


# ============================================
# 5. TEST TIME AUGMENTATION (TTA)
# ============================================

class TestTimeAugmentation:
    """
    Test Time Augmentation - يحسن الدقة 1-3%
    """
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()

    def _horizontal_flip(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flip(x, dims=[-1])

    def _vertical_flip(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flip(x, dims=[-2])

    def _rotate_90(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(x, k=1, dims=[-2, -1])

    def _rotate_180(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(x, k=2, dims=[-2, -1])

    def _rotate_270(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(x, k=3, dims=[-2, -1])

    @torch.no_grad()
    def predict(self, images: torch.Tensor, n_augments: int = 5) -> torch.Tensor:
        """
        Predict with TTA.

        Args:
            images: Input images (B, C, H, W)
            n_augments: Number of augmentations (1-8)

        Returns:
            Averaged predictions
        """
        augmentations = [
            lambda x: x,  # Original
            self._horizontal_flip,
            self._vertical_flip,
            self._rotate_90,
            self._rotate_180,
            self._rotate_270,
            lambda x: self._horizontal_flip(self._rotate_90(x)),
            lambda x: self._vertical_flip(self._rotate_90(x)),
        ][:n_augments]

        predictions = []
        for aug in augmentations:
            aug_images = aug(images).to(self.device)
            outputs = self.model(aug_images)
            probs = F.softmax(outputs['logits'], dim=-1)
            predictions.append(probs)

        # Average predictions
        return torch.stack(predictions).mean(dim=0)


# ============================================
# 6. GRADIENT ACCUMULATION
# ============================================

class GradientAccumulator:
    """
    Gradient Accumulation - لمحاكاة batch size أكبر
    مهم جداً للذاكرة المحدودة
    """
    def __init__(self, accumulation_steps: int = 4):
        self.accumulation_steps = accumulation_steps
        self.current_step = 0

    def should_step(self) -> bool:
        self.current_step += 1
        return self.current_step % self.accumulation_steps == 0

    def reset(self):
        self.current_step = 0


# ============================================
# 7. EXPONENTIAL MOVING AVERAGE (EMA)
# ============================================

class EMAModel:
    """
    Exponential Moving Average of model weights
    يحسن استقرار النموذج والدقة النهائية
    """
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        # Initialize shadow weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        """Update EMA weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + \
                                    (1 - self.decay) * param.data

    def apply_shadow(self):
        """Apply EMA weights for evaluation."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        """Restore original weights after evaluation."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


# ============================================
# 8. KNOWLEDGE DISTILLATION
# ============================================

class KnowledgeDistillationLoss(nn.Module):
    """
    Knowledge Distillation - نقل المعرفة من نموذج كبير
    """
    def __init__(self, temperature: float = 4.0, alpha: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        # Soft targets from teacher
        soft_targets = F.softmax(teacher_logits / self.temperature, dim=-1)
        soft_student = F.log_softmax(student_logits / self.temperature, dim=-1)

        # Distillation loss
        distill_loss = F.kl_div(soft_student, soft_targets, reduction='batchmean') * \
                       (self.temperature ** 2)

        # Hard targets loss
        hard_loss = F.cross_entropy(student_logits, targets)

        return self.alpha * distill_loss + (1 - self.alpha) * hard_loss
