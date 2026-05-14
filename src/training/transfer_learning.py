"""
Transfer Learning Module with Accuracy Metrics
وحدة نقل التعلم مع مقاييس الدقة

Three Transfer Learning Techniques:
1. Feature Extraction (Frozen backbone)
2. Fine-tuning (Partial unfreezing)
3. Full Training (Train from scratch)

Accuracy Metrics:
- ηp (Patch-level accuracy)
- ηw (WSI/Whole-slide accuracy)
- ηtot (Total/Overall accuracy)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from tqdm import tqdm


class TransferLearningMode(Enum):
    """Transfer learning modes"""
    FEATURE_EXTRACTION = "feature_extraction"  # Frozen backbone
    FINE_TUNING = "fine_tuning"                # Partial unfreezing
    FULL_TRAINING = "full_training"            # Train from scratch


@dataclass
class AccuracyMetrics:
    """
    Accuracy Metrics for Medical Image Analysis

    ηp: Patch-level accuracy - accuracy on individual patches/tiles
    ηw: WSI-level accuracy - accuracy on whole slide images (majority voting)
    ηtot: Total accuracy - weighted combination of ηp and ηw
    """
    eta_p: float = 0.0      # Patch-level accuracy (ηp)
    eta_w: float = 0.0      # WSI-level accuracy (ηw)
    eta_tot: float = 0.0    # Total accuracy (ηtot)

    # Additional metrics
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    specificity: float = 0.0

    # Per-class metrics
    class_accuracies: Dict[int, float] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"AccuracyMetrics(\n"
            f"  ηp (Patch): {self.eta_p:.4f}\n"
            f"  ηw (WSI):   {self.eta_w:.4f}\n"
            f"  ηtot:       {self.eta_tot:.4f}\n"
            f"  Precision:  {self.precision:.4f}\n"
            f"  Recall:     {self.recall:.4f}\n"
            f"  F1-Score:   {self.f1_score:.4f}\n"
            f")"
        )


class AccuracyCalculator:
    """
    Calculator for ηp, ηw, and ηtot metrics

    ηp = Correct Patches / Total Patches
    ηw = Correct WSIs / Total WSIs (using majority voting)
    ηtot = α * ηp + (1-α) * ηw
    """

    def __init__(
        self,
        num_classes: int,
        alpha: float = 0.5,  # Weight for combining ηp and ηw
        voting_threshold: float = 0.5
    ):
        """
        Args:
            num_classes: Number of classes
            alpha: Weight for ηp in ηtot calculation (ηtot = α*ηp + (1-α)*ηw)
            voting_threshold: Threshold for majority voting
        """
        self.num_classes = num_classes
        self.alpha = alpha
        self.voting_threshold = voting_threshold

        self.reset()

    def reset(self):
        """Reset all counters"""
        # Patch-level
        self.patch_correct = 0
        self.patch_total = 0
        self.patch_predictions = []
        self.patch_targets = []

        # WSI-level
        self.wsi_predictions = {}  # wsi_id -> list of predictions
        self.wsi_targets = {}      # wsi_id -> true label

        # Per-class
        self.class_correct = {i: 0 for i in range(self.num_classes)}
        self.class_total = {i: 0 for i in range(self.num_classes)}

    def update_patch(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        wsi_ids: Optional[List[str]] = None
    ):
        """
        Update with patch-level predictions.

        Args:
            predictions: Predicted labels or logits (B,) or (B, C)
            targets: True labels (B,)
            wsi_ids: Optional WSI identifiers for each patch
        """
        if predictions.dim() > 1:
            predictions = predictions.argmax(dim=1)

        predictions = predictions.cpu()
        targets = targets.cpu()

        # Patch-level accuracy
        correct = predictions.eq(targets)
        self.patch_correct += correct.sum().item()
        self.patch_total += targets.size(0)

        self.patch_predictions.extend(predictions.tolist())
        self.patch_targets.extend(targets.tolist())

        # Per-class accuracy
        for pred, target in zip(predictions.tolist(), targets.tolist()):
            self.class_total[target] += 1
            if pred == target:
                self.class_correct[target] += 1

        # WSI-level (if wsi_ids provided)
        if wsi_ids is not None:
            for pred, target, wsi_id in zip(predictions.tolist(), targets.tolist(), wsi_ids):
                if wsi_id not in self.wsi_predictions:
                    self.wsi_predictions[wsi_id] = []
                    self.wsi_targets[wsi_id] = target
                self.wsi_predictions[wsi_id].append(pred)

    def update_wsi(
        self,
        wsi_id: str,
        patch_predictions: List[int],
        true_label: int
    ):
        """
        Update with WSI-level data.

        Args:
            wsi_id: WSI identifier
            patch_predictions: List of predictions for patches from this WSI
            true_label: True label for the WSI
        """
        self.wsi_predictions[wsi_id] = patch_predictions
        self.wsi_targets[wsi_id] = true_label

    def compute_eta_p(self) -> float:
        """
        Compute patch-level accuracy (ηp).

        ηp = Number of correctly classified patches / Total number of patches
        """
        if self.patch_total == 0:
            return 0.0
        return self.patch_correct / self.patch_total

    def compute_eta_w(self) -> float:
        """
        Compute WSI-level accuracy (ηw) using majority voting.

        ηw = Number of correctly classified WSIs / Total number of WSIs

        For each WSI, the predicted label is determined by majority voting
        among all patches from that WSI.
        """
        if len(self.wsi_predictions) == 0:
            return self.compute_eta_p()  # Fall back to ηp if no WSI info

        correct = 0
        total = len(self.wsi_predictions)

        for wsi_id, predictions in self.wsi_predictions.items():
            # Majority voting
            vote_counts = np.bincount(predictions, minlength=self.num_classes)
            predicted_label = vote_counts.argmax()

            true_label = self.wsi_targets[wsi_id]
            if predicted_label == true_label:
                correct += 1

        return correct / total if total > 0 else 0.0

    def compute_eta_tot(self) -> float:
        """
        Compute total accuracy (ηtot).

        ηtot = α * ηp + (1 - α) * ηw

        where α is the weight parameter (default 0.5)
        """
        eta_p = self.compute_eta_p()
        eta_w = self.compute_eta_w()
        return self.alpha * eta_p + (1 - self.alpha) * eta_w

    def compute_precision_recall_f1(self) -> Tuple[float, float, float]:
        """Compute precision, recall, and F1-score (macro-averaged)."""
        predictions = np.array(self.patch_predictions)
        targets = np.array(self.patch_targets)

        precisions = []
        recalls = []

        for c in range(self.num_classes):
            tp = ((predictions == c) & (targets == c)).sum()
            fp = ((predictions == c) & (targets != c)).sum()
            fn = ((predictions != c) & (targets == c)).sum()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0

            precisions.append(precision)
            recalls.append(recall)

        macro_precision = np.mean(precisions)
        macro_recall = np.mean(recalls)
        f1 = 2 * macro_precision * macro_recall / (macro_precision + macro_recall) \
            if (macro_precision + macro_recall) > 0 else 0

        return macro_precision, macro_recall, f1

    def compute_all_metrics(self) -> AccuracyMetrics:
        """Compute all accuracy metrics."""
        eta_p = self.compute_eta_p()
        eta_w = self.compute_eta_w()
        eta_tot = self.alpha * eta_p + (1 - self.alpha) * eta_w
        precision, recall, f1 = self.compute_precision_recall_f1()

        # Per-class accuracies
        class_accs = {}
        for c in range(self.num_classes):
            if self.class_total[c] > 0:
                class_accs[c] = self.class_correct[c] / self.class_total[c]
            else:
                class_accs[c] = 0.0

        return AccuracyMetrics(
            eta_p=eta_p,
            eta_w=eta_w,
            eta_tot=eta_tot,
            precision=precision,
            recall=recall,
            f1_score=f1,
            class_accuracies=class_accs
        )


class TransferLearningTrainer:
    """
    Transfer Learning Trainer with Domain Generalization Analysis

    Analyzes how domain generalization decreases as specific-domain
    dataset expands using three transfer learning techniques.
    """

    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        device: torch.device = None,
        alpha: float = 0.5  # Weight for ηtot
    ):
        """
        Args:
            model: The model to train
            num_classes: Number of classes
            device: Computation device
            alpha: Weight for combining ηp and ηw in ηtot
        """
        self.model = model
        self.num_classes = num_classes
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.alpha = alpha

        self.model = self.model.to(self.device)

        # Results storage
        self.results = {
            'feature_extraction': [],
            'fine_tuning': [],
            'full_training': []
        }

    def _freeze_backbone(self, freeze: bool = True):
        """Freeze or unfreeze backbone parameters."""
        for name, param in self.model.named_parameters():
            if 'backbone' in name:
                param.requires_grad = not freeze

    def _freeze_partial(self, freeze_stages: int = 2):
        """Freeze first N stages of backbone."""
        for name, param in self.model.named_parameters():
            if 'backbone' in name:
                # Check stage number
                for i in range(freeze_stages):
                    if f'stages.{i}' in name or f'downsamples.{i}' in name:
                        param.requires_grad = False
                        break
                else:
                    param.requires_grad = True

    def setup_transfer_learning(self, mode: TransferLearningMode):
        """
        Setup model for specific transfer learning mode.

        Args:
            mode: Transfer learning mode
        """
        if mode == TransferLearningMode.FEATURE_EXTRACTION:
            # Freeze entire backbone, only train classifier
            self._freeze_backbone(freeze=True)
            print("Mode: Feature Extraction (Frozen Backbone)")

        elif mode == TransferLearningMode.FINE_TUNING:
            # Freeze early stages, fine-tune later stages
            self._freeze_partial(freeze_stages=2)
            print("Mode: Fine-tuning (Partial Unfreezing)")

        elif mode == TransferLearningMode.FULL_TRAINING:
            # Train everything
            self._freeze_backbone(freeze=False)
            print("Mode: Full Training (From Scratch)")

        # Count trainable parameters
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module
    ) -> AccuracyMetrics:
        """Train for one epoch."""
        self.model.train()
        calculator = AccuracyCalculator(self.num_classes, self.alpha)

        pbar = tqdm(train_loader, desc="Training")
        running_loss = 0.0

        for batch_idx, batch in enumerate(pbar):
            # Handle different batch formats
            if isinstance(batch, (list, tuple)):
                if len(batch) == 2:
                    images, labels = batch
                    wsi_ids = None
                else:
                    images, labels, wsi_ids = batch
            else:
                images, labels = batch['image'], batch['label']
                wsi_ids = batch.get('wsi_id', None)

            images = images.to(self.device)
            labels = labels.to(self.device)

            optimizer.zero_grad()

            outputs = self.model(images)
            logits = outputs['logits']

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # Update metrics
            calculator.update_patch(logits, labels, wsi_ids)

            # Update progress bar
            metrics = calculator.compute_all_metrics()
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.4f}',
                'ηp': f'{metrics.eta_p:.4f}',
                'ηw': f'{metrics.eta_w:.4f}'
            })

        return calculator.compute_all_metrics()

    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
        criterion: nn.Module
    ) -> Tuple[float, AccuracyMetrics]:
        """Validate the model."""
        self.model.eval()
        calculator = AccuracyCalculator(self.num_classes, self.alpha)

        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(val_loader, desc="Validating"):
            if isinstance(batch, (list, tuple)):
                if len(batch) == 2:
                    images, labels = batch
                    wsi_ids = None
                else:
                    images, labels, wsi_ids = batch
            else:
                images, labels = batch['image'], batch['label']
                wsi_ids = batch.get('wsi_id', None)

            images = images.to(self.device)
            labels = labels.to(self.device)

            outputs = self.model(images)
            logits = outputs['logits']

            loss = criterion(logits, labels)
            total_loss += loss.item()
            num_batches += 1

            calculator.update_patch(logits, labels, wsi_ids)

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        metrics = calculator.compute_all_metrics()

        return avg_loss, metrics

    def train_with_transfer_learning(
        self,
        mode: TransferLearningMode,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 50,
        learning_rate: float = 1e-4,
        dataset_fraction: float = 1.0  # For domain generalization analysis
    ) -> Dict[str, List]:
        """
        Train model with specific transfer learning mode.

        Args:
            mode: Transfer learning mode
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs
            learning_rate: Learning rate
            dataset_fraction: Fraction of domain-specific data used

        Returns:
            Training history with ηp, ηw, ηtot for each epoch
        """
        print(f"\n{'='*60}")
        print(f"Transfer Learning Mode: {mode.value}")
        print(f"Dataset Fraction: {dataset_fraction*100:.0f}%")
        print(f"{'='*60}\n")

        # Setup transfer learning mode
        self.setup_transfer_learning(mode)

        # Optimizer (only for trainable parameters)
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=learning_rate
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        criterion = nn.CrossEntropyLoss()

        history = {
            'train_eta_p': [], 'train_eta_w': [], 'train_eta_tot': [],
            'val_eta_p': [], 'val_eta_w': [], 'val_eta_tot': [],
            'val_loss': [], 'dataset_fraction': dataset_fraction
        }

        best_eta_tot = 0.0

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 40)

            # Train
            train_metrics = self.train_epoch(train_loader, optimizer, criterion)

            # Validate
            val_loss, val_metrics = self.validate(val_loader, criterion)

            # Update scheduler
            scheduler.step()

            # Save history
            history['train_eta_p'].append(train_metrics.eta_p)
            history['train_eta_w'].append(train_metrics.eta_w)
            history['train_eta_tot'].append(train_metrics.eta_tot)
            history['val_eta_p'].append(val_metrics.eta_p)
            history['val_eta_w'].append(val_metrics.eta_w)
            history['val_eta_tot'].append(val_metrics.eta_tot)
            history['val_loss'].append(val_loss)

            # Print results
            print(f"\nTrain: ηp={train_metrics.eta_p:.4f}, ηw={train_metrics.eta_w:.4f}, ηtot={train_metrics.eta_tot:.4f}")
            print(f"Val:   ηp={val_metrics.eta_p:.4f}, ηw={val_metrics.eta_w:.4f}, ηtot={val_metrics.eta_tot:.4f}")
            print(f"Val Loss: {val_loss:.4f}")

            if val_metrics.eta_tot > best_eta_tot:
                best_eta_tot = val_metrics.eta_tot
                print(f">> New best ntot: {best_eta_tot:.4f}")

        # Store results
        self.results[mode.value].append({
            'dataset_fraction': dataset_fraction,
            'history': history,
            'best_eta_tot': best_eta_tot,
            'final_metrics': val_metrics
        })

        return history

    def analyze_domain_generalization(
        self,
        train_loader_fn,  # Function that returns loader for given fraction
        val_loader: DataLoader,
        fractions: List[float] = [0.1, 0.25, 0.5, 0.75, 1.0],
        num_epochs: int = 30
    ) -> Dict[str, Dict]:
        """
        Analyze how domain generalization changes with dataset size.

        Args:
            train_loader_fn: Function(fraction) -> DataLoader
            val_loader: Validation loader
            fractions: Dataset fractions to test
            num_epochs: Epochs per experiment

        Returns:
            Analysis results for all modes and fractions
        """
        results = {}

        for mode in TransferLearningMode:
            results[mode.value] = {}

            for fraction in fractions:
                print(f"\n{'#'*60}")
                print(f"# Mode: {mode.value}, Fraction: {fraction*100:.0f}%")
                print(f"{'#'*60}")

                # Reset model weights (would need to reload pretrained)
                train_loader = train_loader_fn(fraction)

                history = self.train_with_transfer_learning(
                    mode=mode,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    num_epochs=num_epochs,
                    dataset_fraction=fraction
                )

                results[mode.value][fraction] = {
                    'final_eta_p': history['val_eta_p'][-1],
                    'final_eta_w': history['val_eta_w'][-1],
                    'final_eta_tot': history['val_eta_tot'][-1],
                    'best_eta_tot': max(history['val_eta_tot']),
                    'history': history
                }

        return results

    def print_comparison_table(self):
        """Print comparison table of all results."""
        print("\n" + "=" * 80)
        print("DOMAIN GENERALIZATION ANALYSIS RESULTS")
        print("=" * 80)
        print(f"{'Mode':<25} {'Fraction':<10} {'ηp':<10} {'ηw':<10} {'ηtot':<10}")
        print("-" * 80)

        for mode, fractions in self.results.items():
            for result in fractions:
                frac = result['dataset_fraction']
                metrics = result['final_metrics']
                print(f"{mode:<25} {frac*100:>6.0f}%    {metrics.eta_p:<10.4f} {metrics.eta_w:<10.4f} {metrics.eta_tot:<10.4f}")

        print("=" * 80)


@dataclass
class DomainGeneralizationRecord:
    """Record for domain generalization analysis."""
    transfer_mode: str
    dataset_fraction: float
    source_eta_tot: float
    target_eta_tot: float
    generalization_gap: float


class DomainGeneralizationAnalyzer:
    """
    Analyzer for domain generalization across transfer learning modes.

    Tracks how performance changes as domain-specific dataset expands.
    """

    def __init__(self):
        self.records: List[DomainGeneralizationRecord] = []
        self.results: Dict[str, Dict[float, Dict]] = {}

    def add_result(
        self,
        transfer_mode: str,
        dataset_fraction: float,
        metrics: AccuracyMetrics,
        source_metrics: Optional[AccuracyMetrics] = None
    ):
        """
        Add a result for analysis.

        Args:
            transfer_mode: Name of transfer learning mode
            dataset_fraction: Fraction of dataset used
            metrics: Metrics on target domain
            source_metrics: Metrics on source domain (if available)
        """
        if transfer_mode not in self.results:
            self.results[transfer_mode] = {}

        self.results[transfer_mode][dataset_fraction] = {
            'eta_p': metrics.eta_p,
            'eta_w': metrics.eta_w,
            'eta_tot': metrics.eta_tot,
            'precision': metrics.precision,
            'recall': metrics.recall,
            'f1_score': metrics.f1_score
        }

        if source_metrics is not None:
            gap = source_metrics.eta_tot - metrics.eta_tot
            self.records.append(DomainGeneralizationRecord(
                transfer_mode=transfer_mode,
                dataset_fraction=dataset_fraction,
                source_eta_tot=source_metrics.eta_tot,
                target_eta_tot=metrics.eta_tot,
                generalization_gap=gap
            ))

    def compute_generalization_gap(
        self,
        source_metrics: 'AccuracyMetrics',
        target_metrics: 'AccuracyMetrics'
    ) -> float:
        """
        Compute generalization gap between source and target.

        Args:
            source_metrics: Metrics on source domain
            target_metrics: Metrics on target domain

        Returns:
            Generalization gap (source - target)
        """
        return source_metrics.eta_tot - target_metrics.eta_tot

    def get_improvement_curve(
        self,
        transfer_mode: str
    ) -> Tuple[List[float], List[float]]:
        """
        Get improvement curve for a transfer mode.

        Args:
            transfer_mode: Name of transfer learning mode

        Returns:
            (fractions, eta_tots) tuple
        """
        if transfer_mode not in self.results:
            return [], []

        fractions = sorted(self.results[transfer_mode].keys())
        eta_tots = [self.results[transfer_mode][f]['eta_tot'] for f in fractions]

        return fractions, eta_tots

    def get_summary(self) -> Dict[str, Dict]:
        """Get summary of all results."""
        summary = {}

        for mode, fractions in self.results.items():
            sorted_fracs = sorted(fractions.keys())
            if len(sorted_fracs) >= 2:
                first = fractions[sorted_fracs[0]]
                last = fractions[sorted_fracs[-1]]
                improvement = last['eta_tot'] - first['eta_tot']
            else:
                improvement = 0.0

            summary[mode] = {
                'fractions_tested': sorted_fracs,
                'best_eta_tot': max(f['eta_tot'] for f in fractions.values()),
                'final_eta_tot': fractions[sorted_fracs[-1]]['eta_tot'] if sorted_fracs else 0,
                'improvement': improvement
            }

        return summary

    def print_summary(self):
        """Print summary table."""
        summary = self.get_summary()

        print("\n" + "=" * 70)
        print("DOMAIN GENERALIZATION SUMMARY")
        print("=" * 70)
        print(f"{'Mode':<25} {'Best ηtot':<12} {'Final ηtot':<12} {'Improvement':<12}")
        print("-" * 70)

        for mode, data in summary.items():
            print(f"{mode:<25} {data['best_eta_tot']:<12.4f} {data['final_eta_tot']:<12.4f} {data['improvement']:+.4f}")

        print("=" * 70)
