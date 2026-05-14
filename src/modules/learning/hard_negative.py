"""
Hard Negative Mining
التنقيب عن العينات السلبية الصعبة
"""

import torch
import torch.nn as nn
from typing import Tuple, List


class HardNegativeMiner:
    """
    Hard Negative Mining for Contrastive Learning

    Finds the hardest negative samples for improved learning.
    Hard negatives are samples that are close in feature space
    but belong to different classes.
    """

    def __init__(
        self,
        margin: float = 0.3,
        num_hard_negatives: int = 5
    ):
        """
        Args:
            margin: Margin for considering a sample as hard
            num_hard_negatives: Number of hard negatives to select
        """
        self.margin = margin
        self.num_hard_negatives = num_hard_negatives

    def mine(
        self,
        anchors: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
        anchor_labels: torch.Tensor,
        negative_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Mine hard negatives.

        Args:
            anchors: Anchor features (N, D)
            positives: Positive features (N, D)
            negatives: Candidate negative features (M, D)
            anchor_labels: Labels for anchors (N,)
            negative_labels: Labels for negatives (M,)

        Returns:
            hard_negatives: Selected hard negatives (N, D)
            hard_indices: Indices of selected negatives (N,)
        """
        batch_size = anchors.size(0)
        device = anchors.device

        hard_negatives = []
        hard_indices = []

        for i in range(batch_size):
            anchor = anchors[i:i+1]
            anchor_label = anchor_labels[i]

            # Find negatives with different labels
            mask = negative_labels != anchor_label
            valid_negatives = negatives[mask]

            if valid_negatives.size(0) == 0:
                # No valid negatives, use random
                hard_negatives.append(negatives[0])
                hard_indices.append(0)
                continue

            # Compute distances
            distances = torch.cdist(anchor, valid_negatives).squeeze(0)

            # Semi-hard mining: distance < anchor-positive distance + margin
            ap_distance = torch.cdist(anchor, positives[i:i+1]).squeeze()

            semi_hard_mask = (distances > ap_distance) & (distances < ap_distance + self.margin)

            if semi_hard_mask.any():
                # Select hardest among semi-hard
                semi_hard_distances = distances.clone()
                semi_hard_distances[~semi_hard_mask] = float('inf')
                hard_idx = semi_hard_distances.argmin()
            else:
                # Fall back to hardest negative
                hard_idx = distances.argmin()

            hard_negatives.append(valid_negatives[hard_idx])
            hard_indices.append(hard_idx)

        hard_negatives = torch.stack(hard_negatives)
        hard_indices = torch.tensor(hard_indices, device=device)

        return hard_negatives, hard_indices

    def mine_batch(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Mine triplets from a batch.

        Args:
            features: Batch features (N, D)
            labels: Batch labels (N,)

        Returns:
            anchors, positives, negatives: Selected triplets
        """
        batch_size = features.size(0)
        device = features.device

        anchors = []
        positives = []
        negatives = []

        for i in range(batch_size):
            anchor = features[i]
            anchor_label = labels[i]

            # Find positives (same label)
            pos_mask = (labels == anchor_label) & (torch.arange(batch_size, device=device) != i)
            # Find negatives (different label)
            neg_mask = labels != anchor_label

            if not pos_mask.any() or not neg_mask.any():
                continue

            # Select random positive
            pos_indices = pos_mask.nonzero().squeeze(-1)
            pos_idx = pos_indices[torch.randint(len(pos_indices), (1,))]
            positive = features[pos_idx.squeeze()]

            # Select hard negative
            neg_features = features[neg_mask]
            distances = torch.cdist(anchor.unsqueeze(0), neg_features).squeeze()
            hard_neg_idx = distances.argmin()
            negative = neg_features[hard_neg_idx]

            anchors.append(anchor)
            positives.append(positive)
            negatives.append(negative)

        if not anchors:
            return None, None, None

        return torch.stack(anchors), torch.stack(positives), torch.stack(negatives)
