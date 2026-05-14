"""
Evaluation Metrics
مقاييس التقييم

Includes:
- ηp (Patch-level accuracy)
- ηw (WSI-level accuracy)
- ηtot (Total accuracy)
- Standard classification metrics
- Retrieval metrics
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)
from dataclasses import dataclass, field


@dataclass
class ClassificationMetrics:
    """Standard classification metrics"""
    accuracy: float = 0.0
    precision_macro: float = 0.0
    precision_weighted: float = 0.0
    recall_macro: float = 0.0
    recall_weighted: float = 0.0
    f1_macro: float = 0.0
    f1_weighted: float = 0.0
    specificity: float = 0.0
    auc_roc: float = 0.0
    auc_pr: float = 0.0


@dataclass
class MedicalImageMetrics:
    """
    Complete metrics for Medical Image Analysis

    Includes:
    - ηp: Patch-level accuracy
    - ηw: WSI/Image-level accuracy (with majority voting)
    - ηtot: Combined total accuracy
    - Standard classification metrics
    """
    # Primary metrics (η)
    eta_p: float = 0.0          # Patch-level accuracy
    eta_w: float = 0.0          # WSI-level accuracy
    eta_tot: float = 0.0        # Total accuracy

    # Standard metrics
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    specificity: float = 0.0

    # Per-class
    class_accuracies: Dict[str, float] = field(default_factory=dict)
    class_precisions: Dict[str, float] = field(default_factory=dict)
    class_recalls: Dict[str, float] = field(default_factory=dict)

    # Confusion matrix
    confusion_matrix: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary"""
        return {
            'eta_p': self.eta_p,
            'eta_w': self.eta_w,
            'eta_tot': self.eta_tot,
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'specificity': self.specificity
        }

    def __str__(self) -> str:
        return (
            f"MedicalImageMetrics:\n"
            f"  ηp (Patch-level):  {self.eta_p:.4f}\n"
            f"  ηw (WSI-level):    {self.eta_w:.4f}\n"
            f"  ηtot (Total):      {self.eta_tot:.4f}\n"
            f"  Accuracy:          {self.accuracy:.4f}\n"
            f"  Precision:         {self.precision:.4f}\n"
            f"  Recall:            {self.recall:.4f}\n"
            f"  F1-Score:          {self.f1_score:.4f}\n"
            f"  Specificity:       {self.specificity:.4f}"
        )


@dataclass
class RetrievalMetrics:
    """Metrics for image retrieval evaluation"""
    precision_at_k: Dict[int, float] = field(default_factory=dict)  # P@K
    recall_at_k: Dict[int, float] = field(default_factory=dict)     # R@K
    map_score: float = 0.0                                           # Mean Average Precision
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)       # NDCG@K
    mrr: float = 0.0                                                 # Mean Reciprocal Rank


def compute_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Compute classification metrics.

    Args:
        predictions: Model predictions (logits or class indices)
        targets: Ground truth labels
        num_classes: Number of classes
        class_names: Optional class names

    Returns:
        Dictionary with metrics
    """
    # Convert to numpy (handle both PyTorch tensors and numpy arrays)
    if isinstance(predictions, np.ndarray):
        preds = predictions.argmax(axis=1) if predictions.ndim > 1 else predictions
    else:
        preds = predictions.argmax(dim=1).cpu().numpy() if predictions.dim() > 1 else predictions.cpu().numpy()

    if isinstance(targets, np.ndarray):
        targets = targets
    else:
        targets = targets.cpu().numpy()

    # Basic metrics
    metrics = {
        'accuracy': accuracy_score(targets, preds),
        'precision_macro': precision_score(targets, preds, average='macro', zero_division=0),
        'recall_macro': recall_score(targets, preds, average='macro', zero_division=0),
        'f1_macro': f1_score(targets, preds, average='macro', zero_division=0),
        'precision_weighted': precision_score(targets, preds, average='weighted', zero_division=0),
        'recall_weighted': recall_score(targets, preds, average='weighted', zero_division=0),
        'f1_weighted': f1_score(targets, preds, average='weighted', zero_division=0),
    }

    # Per-class metrics
    precision_per_class = precision_score(targets, preds, average=None, zero_division=0)
    recall_per_class = recall_score(targets, preds, average=None, zero_division=0)
    f1_per_class = f1_score(targets, preds, average=None, zero_division=0)

    for i in range(min(len(precision_per_class), num_classes)):
        class_name = class_names[i] if class_names else f'class_{i}'
        metrics[f'precision_{class_name}'] = precision_per_class[i]
        metrics[f'recall_{class_name}'] = recall_per_class[i]
        metrics[f'f1_{class_name}'] = f1_per_class[i]

    return metrics


def compute_eta_metrics(
    patch_predictions: torch.Tensor,
    patch_targets: torch.Tensor,
    wsi_ids: Optional[List[str]] = None,
    num_classes: int = 5,
    alpha: float = 0.5
) -> MedicalImageMetrics:
    """
    Compute ηp, ηw, and ηtot metrics.

    Args:
        patch_predictions: Predictions for patches
        patch_targets: Ground truth for patches
        wsi_ids: WSI identifiers for grouping patches
        num_classes: Number of classes
        alpha: Weight for combining ηp and ηw (ηtot = α*ηp + (1-α)*ηw)

    Returns:
        MedicalImageMetrics with all metrics
    """
    # Convert to numpy
    if patch_predictions.dim() > 1:
        preds = patch_predictions.argmax(dim=1).cpu().numpy()
    else:
        preds = patch_predictions.cpu().numpy()

    targets = patch_targets.cpu().numpy()

    # ηp: Patch-level accuracy
    eta_p = accuracy_score(targets, preds)

    # ηw: WSI-level accuracy (with majority voting)
    if wsi_ids is not None:
        # Group predictions by WSI
        wsi_predictions = {}
        wsi_targets_dict = {}

        for pred, target, wsi_id in zip(preds, targets, wsi_ids):
            if wsi_id not in wsi_predictions:
                wsi_predictions[wsi_id] = []
                wsi_targets_dict[wsi_id] = target
            wsi_predictions[wsi_id].append(pred)

        # Majority voting for each WSI
        wsi_correct = 0
        for wsi_id, predictions in wsi_predictions.items():
            vote_counts = np.bincount(predictions, minlength=num_classes)
            wsi_pred = vote_counts.argmax()
            if wsi_pred == wsi_targets_dict[wsi_id]:
                wsi_correct += 1

        eta_w = wsi_correct / len(wsi_predictions) if wsi_predictions else eta_p
    else:
        eta_w = eta_p  # Fall back to patch-level if no WSI info

    # ηtot: Combined accuracy
    eta_tot = alpha * eta_p + (1 - alpha) * eta_w

    # Standard metrics
    precision = precision_score(targets, preds, average='macro', zero_division=0)
    recall = recall_score(targets, preds, average='macro', zero_division=0)
    f1 = f1_score(targets, preds, average='macro', zero_division=0)

    # Specificity (for binary or averaged for multi-class)
    cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))
    specificities = []
    for i in range(num_classes):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificities.append(spec)
    specificity = np.mean(specificities)

    # Per-class accuracies
    class_accs = {}
    for i in range(num_classes):
        class_mask = targets == i
        if class_mask.sum() > 0:
            class_accs[str(i)] = (preds[class_mask] == i).mean()
        else:
            class_accs[str(i)] = 0.0

    return MedicalImageMetrics(
        eta_p=eta_p,
        eta_w=eta_w,
        eta_tot=eta_tot,
        accuracy=eta_p,
        precision=precision,
        recall=recall,
        f1_score=f1,
        specificity=specificity,
        class_accuracies=class_accs,
        confusion_matrix=cm
    )


def compute_retrieval_metrics(
    query_labels: np.ndarray,
    retrieved_labels: np.ndarray,
    k_values: List[int] = [1, 5, 10, 20]
) -> RetrievalMetrics:
    """
    Compute retrieval metrics.

    Args:
        query_labels: Labels of query images (N,)
        retrieved_labels: Labels of retrieved images (N, K)
        k_values: Values of K for P@K, R@K, NDCG@K

    Returns:
        RetrievalMetrics
    """
    n_queries = len(query_labels)
    max_k = retrieved_labels.shape[1]

    metrics = RetrievalMetrics()

    # Precision@K and Recall@K
    for k in k_values:
        if k > max_k:
            continue

        precisions = []
        recalls = []

        for i in range(n_queries):
            query_label = query_labels[i]
            retrieved = retrieved_labels[i, :k]

            # Number of relevant items in top-k
            relevant_in_k = (retrieved == query_label).sum()

            # Total relevant items (assuming we know ground truth)
            # For simplicity, using the number of same-class items in all retrieved
            total_relevant = (retrieved_labels[i] == query_label).sum()

            precision = relevant_in_k / k
            recall = relevant_in_k / total_relevant if total_relevant > 0 else 0

            precisions.append(precision)
            recalls.append(recall)

        metrics.precision_at_k[k] = np.mean(precisions)
        metrics.recall_at_k[k] = np.mean(recalls)

    # Mean Average Precision (MAP)
    aps = []
    for i in range(n_queries):
        query_label = query_labels[i]
        retrieved = retrieved_labels[i]

        # Binary relevance
        relevance = (retrieved == query_label).astype(float)

        # Compute AP
        if relevance.sum() > 0:
            precisions_at_k = np.cumsum(relevance) / np.arange(1, len(relevance) + 1)
            ap = (precisions_at_k * relevance).sum() / relevance.sum()
        else:
            ap = 0

        aps.append(ap)

    metrics.map_score = np.mean(aps)

    # Mean Reciprocal Rank (MRR)
    rrs = []
    for i in range(n_queries):
        query_label = query_labels[i]
        retrieved = retrieved_labels[i]

        # Find first relevant item
        relevant_positions = np.where(retrieved == query_label)[0]
        if len(relevant_positions) > 0:
            rr = 1.0 / (relevant_positions[0] + 1)
        else:
            rr = 0

        rrs.append(rr)

    metrics.mrr = np.mean(rrs)

    # NDCG@K
    for k in k_values:
        if k > max_k:
            continue

        ndcgs = []
        for i in range(n_queries):
            query_label = query_labels[i]
            retrieved = retrieved_labels[i, :k]

            # Binary relevance
            relevance = (retrieved == query_label).astype(float)

            # DCG
            dcg = (relevance / np.log2(np.arange(2, k + 2))).sum()

            # Ideal DCG (all relevant at top)
            ideal_relevance = np.sort(relevance)[::-1]
            idcg = (ideal_relevance / np.log2(np.arange(2, k + 2))).sum()

            ndcg = dcg / idcg if idcg > 0 else 0
            ndcgs.append(ndcg)

        metrics.ndcg_at_k[k] = np.mean(ndcgs)

    return metrics


class MetricTracker:
    """Tracks metrics during training."""

    def __init__(self, num_classes: int = 5, alpha: float = 0.5):
        self.num_classes = num_classes
        self.alpha = alpha
        self.reset()

    def reset(self):
        """Reset all tracked values."""
        self.loss = 0.0
        self.correct = 0
        self.total = 0
        self.all_preds = []
        self.all_targets = []
        self.all_wsi_ids = []

    def update(
        self,
        loss: float,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        wsi_ids: Optional[List[str]] = None
    ):
        """Update tracked values."""
        batch_size = targets.size(0)

        self.loss += loss * batch_size
        self.total += batch_size

        if predictions.dim() > 1:
            preds = predictions.argmax(dim=1)
        else:
            preds = predictions

        self.correct += preds.eq(targets).sum().item()
        self.all_preds.extend(preds.cpu().tolist())
        self.all_targets.extend(targets.cpu().tolist())

        if wsi_ids is not None:
            self.all_wsi_ids.extend(wsi_ids)

    def get_metrics(self) -> Dict[str, float]:
        """Get computed metrics as dictionary."""
        if self.total == 0:
            return {'loss': 0.0, 'accuracy': 0.0}

        return {
            'loss': self.loss / self.total,
            'accuracy': 100.0 * self.correct / self.total
        }

    def get_full_metrics(self) -> MedicalImageMetrics:
        """Get computed metrics including ηp, ηw, ηtot."""
        preds = torch.tensor(self.all_preds)
        targets = torch.tensor(self.all_targets)
        wsi_ids = self.all_wsi_ids if self.all_wsi_ids else None

        metrics = compute_eta_metrics(
            preds, targets,
            wsi_ids=wsi_ids,
            num_classes=self.num_classes,
            alpha=self.alpha
        )

        return metrics

    def get_loss(self) -> float:
        """Get average loss."""
        return self.loss / max(self.total, 1)


def compute_confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int
) -> np.ndarray:
    """Compute confusion matrix."""
    if predictions.dim() > 1:
        preds = predictions.argmax(dim=1).cpu().numpy()
    else:
        preds = predictions.cpu().numpy()

    targets = targets.cpu().numpy()

    return confusion_matrix(targets, preds, labels=list(range(num_classes)))


def get_classification_report(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    class_names: Optional[List[str]] = None
) -> str:
    """Get detailed classification report."""
    if predictions.dim() > 1:
        preds = predictions.argmax(dim=1).cpu().numpy()
    else:
        preds = predictions.cpu().numpy()

    targets = targets.cpu().numpy()

    return classification_report(
        targets, preds,
        target_names=class_names,
        zero_division=0
    )
