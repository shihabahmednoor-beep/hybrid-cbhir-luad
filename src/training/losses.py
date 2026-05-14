"""
Loss Functions
دوال الخسارة
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Reference:
        Lin et al. "Focal Loss for Dense Object Detection" (ICCV 2017)
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            inputs: Predictions (N, C)
            targets: Ground truth labels (N,)

        Returns:
            Focal loss value
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)

        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Loss for better generalization.

    Softens the target distribution to prevent overconfidence.
    """

    def __init__(
        self,
        num_classes: int,
        smoothing: float = 0.1
    ):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            inputs: Predictions (N, C)
            targets: Ground truth labels (N,)

        Returns:
            Smoothed cross entropy loss
        """
        log_probs = F.log_softmax(inputs, dim=-1)

        # Create smoothed targets
        smooth_targets = torch.zeros_like(log_probs)
        smooth_targets.fill_(self.smoothing / (self.num_classes - 1))
        smooth_targets.scatter_(1, targets.unsqueeze(1), self.confidence)

        loss = (-smooth_targets * log_probs).sum(dim=-1)
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    Combined Loss for Medical Image Analysis

    Combines:
    - Classification loss (CE or Focal)
    - Triplet loss (optional)
    - Feature regularization (optional)
    """

    def __init__(
        self,
        num_classes: int,
        use_focal: bool = False,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        triplet_weight: float = 0.0,
        triplet_margin: float = 0.3,
        feature_reg_weight: float = 0.0
    ):
        super().__init__()

        # Classification loss
        if use_focal:
            self.cls_loss = FocalLoss(gamma=focal_gamma)
        elif label_smoothing > 0:
            self.cls_loss = LabelSmoothingLoss(num_classes, label_smoothing)
        else:
            self.cls_loss = nn.CrossEntropyLoss()

        # Triplet loss
        self.triplet_weight = triplet_weight
        if triplet_weight > 0:
            self.triplet_loss = nn.TripletMarginLoss(margin=triplet_margin)

        # Feature regularization
        self.feature_reg_weight = feature_reg_weight

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        triplet_data: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.

        Args:
            outputs: Model outputs with 'logits' and 'features'
            targets: Ground truth labels
            triplet_data: Optional triplet samples

        Returns:
            Dictionary with individual and total losses
        """
        losses = {}

        # Classification loss
        cls_loss = self.cls_loss(outputs['logits'], targets)
        losses['classification'] = cls_loss
        total_loss = cls_loss

        # Triplet loss
        if self.triplet_weight > 0 and triplet_data is not None:
            triplet_loss = self.triplet_loss(
                triplet_data['anchor'],
                triplet_data['positive'],
                triplet_data['negative']
            )
            losses['triplet'] = triplet_loss
            total_loss = total_loss + self.triplet_weight * triplet_loss

        # Feature regularization (L2 norm)
        if self.feature_reg_weight > 0:
            features = outputs['features']
            reg_loss = features.norm(2, dim=1).mean()
            losses['regularization'] = reg_loss
            total_loss = total_loss + self.feature_reg_weight * reg_loss

        losses['total'] = total_loss
        return losses
