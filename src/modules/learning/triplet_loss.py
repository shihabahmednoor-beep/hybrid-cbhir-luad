"""
Triplet Loss
دالة خسارة Triplet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TripletLoss(nn.Module):
    """
    Triplet Loss for Contrastive Learning

    Learns embeddings where similar samples are close
    and dissimilar samples are far apart.

    Loss = max(0, d(a,p) - d(a,n) + margin)

    where:
        a = anchor
        p = positive (same class as anchor)
        n = negative (different class from anchor)
    """

    def __init__(
        self,
        margin: float = 0.3,
        distance: str = 'euclidean',
        reduction: str = 'mean'
    ):
        """
        Args:
            margin: Margin between positive and negative distances
            distance: Distance metric ('euclidean' or 'cosine')
            reduction: Reduction method ('mean', 'sum', or 'none')
        """
        super().__init__()
        self.margin = margin
        self.distance = distance
        self.reduction = reduction

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute triplet loss.

        Args:
            anchor: Anchor embeddings (N, D)
            positive: Positive embeddings (N, D)
            negative: Negative embeddings (N, D)

        Returns:
            Loss value
        """
        if self.distance == 'euclidean':
            pos_dist = F.pairwise_distance(anchor, positive)
            neg_dist = F.pairwise_distance(anchor, negative)
        elif self.distance == 'cosine':
            pos_dist = 1 - F.cosine_similarity(anchor, positive)
            neg_dist = 1 - F.cosine_similarity(anchor, negative)
        else:
            raise ValueError(f"Unknown distance: {self.distance}")

        loss = F.relu(pos_dist - neg_dist + self.margin)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class BatchHardTripletLoss(nn.Module):
    """
    Batch Hard Triplet Loss

    For each anchor, selects:
    - Hardest positive: furthest sample with same label
    - Hardest negative: closest sample with different label
    """

    def __init__(
        self,
        margin: float = 0.3,
        soft_margin: bool = False
    ):
        super().__init__()
        self.margin = margin
        self.soft_margin = soft_margin

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute batch hard triplet loss.

        Args:
            embeddings: Batch embeddings (N, D)
            labels: Batch labels (N,)

        Returns:
            Loss value
        """
        # Pairwise distances
        pairwise_dist = torch.cdist(embeddings, embeddings, p=2)

        # Mask for valid triplets
        labels = labels.unsqueeze(0)
        labels_equal = labels == labels.t()
        labels_not_equal = ~labels_equal

        # Mask diagonal (same sample)
        mask_diag = torch.eye(embeddings.size(0), device=embeddings.device).bool()
        labels_equal = labels_equal & ~mask_diag

        # Hardest positive
        # Set invalid positives to 0 distance
        positive_dist = pairwise_dist * labels_equal.float()
        hardest_positive_dist = positive_dist.max(dim=1)[0]

        # Hardest negative
        # Set invalid negatives to large distance
        negative_dist = pairwise_dist + labels_equal.float() * 1e6
        hardest_negative_dist = negative_dist.min(dim=1)[0]

        # Triplet loss
        if self.soft_margin:
            loss = torch.log1p(torch.exp(hardest_positive_dist - hardest_negative_dist))
        else:
            loss = F.relu(hardest_positive_dist - hardest_negative_dist + self.margin)

        # Only count valid triplets
        valid = hardest_positive_dist > 0
        if valid.any():
            loss = loss[valid].mean()
        else:
            loss = torch.tensor(0.0, device=embeddings.device)

        return loss


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss (Pair-based)

    For positive pairs: minimize distance
    For negative pairs: maximize distance (up to margin)
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        y: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x1, x2: Pair embeddings (N, D)
            y: Labels (N,) - 1 for positive pair, 0 for negative

        Returns:
            Loss value
        """
        dist = F.pairwise_distance(x1, x2)

        # Positive pairs: minimize distance
        pos_loss = y * dist.pow(2)

        # Negative pairs: maximize distance (up to margin)
        neg_loss = (1 - y) * F.relu(self.margin - dist).pow(2)

        loss = (pos_loss + neg_loss).mean()

        return loss
