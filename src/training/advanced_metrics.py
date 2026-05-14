"""
Advanced Evaluation Metrics
مقاييس التقييم المتقدمة

Additional metrics for comprehensive model evaluation and comparison.
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from sklearn.metrics import (
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    top_k_accuracy_score,
    log_loss,
    brier_score_loss
)
from scipy import stats


@dataclass
class AdvancedMetrics:
    """
    Advanced evaluation metrics for medical image classification.

    Includes:
    - Cohen's Kappa (κ) - Agreement beyond chance
    - Matthews Correlation Coefficient (MCC) - Balanced measure
    - Balanced Accuracy - For imbalanced datasets
    - Top-K Accuracy - Multi-label performance
    - Log Loss (Cross-Entropy) - Probability calibration
    - Brier Score - Probability accuracy
    - Expected Calibration Error (ECE)
    - Statistical significance tests
    """
    # Agreement Metrics
    cohens_kappa: float = 0.0
    weighted_kappa: float = 0.0

    # Correlation Metrics
    mcc: float = 0.0  # Matthews Correlation Coefficient

    # Balanced Metrics
    balanced_accuracy: float = 0.0
    geometric_mean: float = 0.0  # G-Mean

    # Top-K Metrics
    top_1_accuracy: float = 0.0
    top_3_accuracy: float = 0.0
    top_5_accuracy: float = 0.0

    # Probability Metrics
    log_loss: float = 0.0
    brier_score: float = 0.0
    expected_calibration_error: float = 0.0

    # Per-class metrics
    per_class_sensitivity: Dict[str, float] = field(default_factory=dict)
    per_class_specificity: Dict[str, float] = field(default_factory=dict)
    per_class_ppv: Dict[str, float] = field(default_factory=dict)  # Positive Predictive Value
    per_class_npv: Dict[str, float] = field(default_factory=dict)  # Negative Predictive Value

    # Medical-specific
    youden_index: float = 0.0  # Sensitivity + Specificity - 1
    diagnostic_odds_ratio: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        d = {
            'cohens_kappa': self.cohens_kappa,
            'weighted_kappa': self.weighted_kappa,
            'mcc': self.mcc,
            'balanced_accuracy': self.balanced_accuracy,
            'geometric_mean': self.geometric_mean,
            'top_1_accuracy': self.top_1_accuracy,
            'top_3_accuracy': self.top_3_accuracy,
            'top_5_accuracy': self.top_5_accuracy,
            'log_loss': self.log_loss,
            'brier_score': self.brier_score,
            'expected_calibration_error': self.expected_calibration_error,
            'youden_index': self.youden_index,
            'diagnostic_odds_ratio': self.diagnostic_odds_ratio
        }
        # Per-class metrics
        for cls, val in self.per_class_sensitivity.items():
            d[f'sensitivity_{cls}'] = val
        for cls, val in self.per_class_specificity.items():
            d[f'specificity_{cls}'] = val
        for cls, val in self.per_class_ppv.items():
            d[f'ppv_{cls}'] = val
        for cls, val in self.per_class_npv.items():
            d[f'npv_{cls}'] = val
        return d

    def __str__(self) -> str:
        return (
            f"Advanced Metrics:\n"
            f"  Cohen's Kappa:       {self.cohens_kappa:.4f}\n"
            f"  Weighted Kappa:      {self.weighted_kappa:.4f}\n"
            f"  MCC:                 {self.mcc:.4f}\n"
            f"  Balanced Accuracy:   {self.balanced_accuracy:.4f}\n"
            f"  G-Mean:              {self.geometric_mean:.4f}\n"
            f"  Top-1 Accuracy:      {self.top_1_accuracy:.4f}\n"
            f"  Top-3 Accuracy:      {self.top_3_accuracy:.4f}\n"
            f"  Log Loss:            {self.log_loss:.4f}\n"
            f"  Brier Score:         {self.brier_score:.4f}\n"
            f"  ECE:                 {self.expected_calibration_error:.4f}\n"
            f"  Youden's Index:      {self.youden_index:.4f}"
        )


def compute_advanced_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    num_classes: int = 5,
    class_names: Optional[List[str]] = None
) -> AdvancedMetrics:
    """
    Compute advanced evaluation metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities (N, num_classes)
        num_classes: Number of classes
        class_names: Names of classes

    Returns:
        AdvancedMetrics object
    """
    metrics = AdvancedMetrics()

    # Cohen's Kappa
    try:
        metrics.cohens_kappa = cohen_kappa_score(y_true, y_pred)
        metrics.weighted_kappa = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    except:
        metrics.cohens_kappa = 0.0
        metrics.weighted_kappa = 0.0

    # Matthews Correlation Coefficient
    try:
        metrics.mcc = matthews_corrcoef(y_true, y_pred)
    except:
        metrics.mcc = 0.0

    # Balanced Accuracy
    metrics.balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

    # Geometric Mean (G-Mean)
    sensitivities = []
    specificities = []
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        tn = np.sum((y_true != c) & (y_pred != c))
        fp = np.sum((y_true != c) & (y_pred == c))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0

        sensitivities.append(sens)
        specificities.append(spec)

        class_name = class_names[c] if class_names else str(c)
        metrics.per_class_sensitivity[class_name] = sens
        metrics.per_class_specificity[class_name] = spec
        metrics.per_class_ppv[class_name] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics.per_class_npv[class_name] = tn / (tn + fn) if (tn + fn) > 0 else 0

    # G-Mean
    metrics.geometric_mean = np.sqrt(np.prod(sensitivities)) if all(s > 0 for s in sensitivities) else 0

    # Youden's Index (average)
    metrics.youden_index = np.mean(sensitivities) + np.mean(specificities) - 1

    # Diagnostic Odds Ratio
    avg_sens = np.mean(sensitivities)
    avg_spec = np.mean(specificities)
    if avg_sens < 1 and avg_spec > 0:
        metrics.diagnostic_odds_ratio = (avg_sens / (1 - avg_sens)) * (avg_spec / (1 - avg_spec))
    else:
        metrics.diagnostic_odds_ratio = float('inf') if avg_sens == 1 else 0

    # Probability-based metrics
    if y_prob is not None:
        # All class labels (needed when val set doesn't contain all classes)
        all_labels = list(range(num_classes))

        # Top-K Accuracy
        try:
            metrics.top_1_accuracy = top_k_accuracy_score(y_true, y_prob, k=1, labels=all_labels)
        except:
            metrics.top_1_accuracy = np.mean(y_true == y_pred)
        if num_classes >= 3:
            try:
                metrics.top_3_accuracy = top_k_accuracy_score(y_true, y_prob, k=min(3, num_classes), labels=all_labels)
            except:
                metrics.top_3_accuracy = metrics.top_1_accuracy
        if num_classes >= 5:
            try:
                metrics.top_5_accuracy = top_k_accuracy_score(y_true, y_prob, k=min(5, num_classes), labels=all_labels)
            except:
                metrics.top_5_accuracy = metrics.top_1_accuracy

        # Log Loss
        try:
            metrics.log_loss = log_loss(y_true, y_prob, labels=all_labels)
        except:
            metrics.log_loss = 0.0

        # Brier Score (multi-class)
        try:
            y_true_onehot = np.eye(num_classes)[y_true]
            metrics.brier_score = np.mean(np.sum((y_prob - y_true_onehot) ** 2, axis=1))
        except:
            metrics.brier_score = 0.0

        # Expected Calibration Error (ECE)
        metrics.expected_calibration_error = compute_ece(y_true, y_prob, n_bins=10)
    else:
        metrics.top_1_accuracy = (y_pred == y_true).mean()

    return metrics


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> float:
    """
    Compute Expected Calibration Error.

    Args:
        y_true: Ground truth labels
        y_prob: Prediction probabilities
        n_bins: Number of bins

    Returns:
        ECE value
    """
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)

    ece = 0.0
    bin_boundaries = np.linspace(0, 1, n_bins + 1)

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += np.abs(avg_confidence - avg_accuracy) * prop_in_bin

    return ece


@dataclass
class StatisticalTestResults:
    """Results of statistical significance tests."""
    test_name: str = ""
    statistic: float = 0.0
    p_value: float = 0.0
    significant: bool = False
    confidence_level: float = 0.95

    def __str__(self) -> str:
        sig_str = "YES" if self.significant else "NO"
        return (
            f"{self.test_name}:\n"
            f"  Statistic: {self.statistic:.4f}\n"
            f"  P-value: {self.p_value:.6f}\n"
            f"  Significant (α={1-self.confidence_level}): {sig_str}"
        )


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    confidence_level: float = 0.95
) -> StatisticalTestResults:
    """
    McNemar's test for comparing two classifiers.

    Args:
        y_true: Ground truth
        y_pred_1: Predictions from model 1
        y_pred_2: Predictions from model 2
        confidence_level: Confidence level

    Returns:
        StatisticalTestResults
    """
    correct_1 = (y_pred_1 == y_true)
    correct_2 = (y_pred_2 == y_true)

    # Contingency table
    b = np.sum(correct_1 & ~correct_2)  # Model 1 correct, Model 2 wrong
    c = np.sum(~correct_1 & correct_2)  # Model 1 wrong, Model 2 correct

    # McNemar's test statistic
    if b + c > 0:
        statistic = ((abs(b - c) - 1) ** 2) / (b + c)
        # Chi-squared distribution with 1 df
        p_value = 1 - stats.chi2.cdf(statistic, df=1)
    else:
        statistic = 0.0
        p_value = 1.0

    alpha = 1 - confidence_level

    return StatisticalTestResults(
        test_name="McNemar's Test",
        statistic=statistic,
        p_value=p_value,
        significant=p_value < alpha,
        confidence_level=confidence_level
    )


def paired_t_test(
    scores_1: np.ndarray,
    scores_2: np.ndarray,
    confidence_level: float = 0.95
) -> StatisticalTestResults:
    """
    Paired t-test for comparing performance scores.

    Args:
        scores_1: Scores from experiment 1
        scores_2: Scores from experiment 2
        confidence_level: Confidence level

    Returns:
        StatisticalTestResults
    """
    statistic, p_value = stats.ttest_rel(scores_1, scores_2)
    alpha = 1 - confidence_level

    return StatisticalTestResults(
        test_name="Paired t-Test",
        statistic=statistic,
        p_value=p_value,
        significant=p_value < alpha,
        confidence_level=confidence_level
    )


def wilcoxon_test(
    scores_1: np.ndarray,
    scores_2: np.ndarray,
    confidence_level: float = 0.95
) -> StatisticalTestResults:
    """
    Wilcoxon signed-rank test (non-parametric alternative to t-test).

    Args:
        scores_1: Scores from experiment 1
        scores_2: Scores from experiment 2
        confidence_level: Confidence level

    Returns:
        StatisticalTestResults
    """
    try:
        statistic, p_value = stats.wilcoxon(scores_1, scores_2)
    except:
        statistic, p_value = 0.0, 1.0

    alpha = 1 - confidence_level

    return StatisticalTestResults(
        test_name="Wilcoxon Signed-Rank Test",
        statistic=statistic,
        p_value=p_value,
        significant=p_value < alpha,
        confidence_level=confidence_level
    )


def compute_confidence_interval(
    values: np.ndarray,
    confidence_level: float = 0.95
) -> Tuple[float, float, float]:
    """
    Compute confidence interval for mean.

    Args:
        values: Array of values
        confidence_level: Confidence level

    Returns:
        (mean, lower_bound, upper_bound)
    """
    n = len(values)
    mean = np.mean(values)
    se = stats.sem(values)
    h = se * stats.t.ppf((1 + confidence_level) / 2, n - 1)

    return mean, mean - h, mean + h


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_func,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95
) -> Tuple[float, float, float]:
    """
    Bootstrap confidence interval for any metric.

    Args:
        y_true: Ground truth
        y_pred: Predictions
        metric_func: Function to compute metric
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level

    Returns:
        (mean, lower_bound, upper_bound)
    """
    n = len(y_true)
    bootstrap_scores = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(n, n, replace=True)
        score = metric_func(y_true[indices], y_pred[indices])
        bootstrap_scores.append(score)

    bootstrap_scores = np.array(bootstrap_scores)
    mean = np.mean(bootstrap_scores)

    alpha = (1 - confidence_level) / 2
    lower = np.percentile(bootstrap_scores, alpha * 100)
    upper = np.percentile(bootstrap_scores, (1 - alpha) * 100)

    return mean, lower, upper


class MetricsComparator:
    """Compare metrics between experiments with statistical tests."""

    def __init__(self):
        self.experiments = {}

    def add_experiment(
        self,
        name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ):
        """Add experiment results."""
        self.experiments[name] = {
            'y_true': y_true,
            'y_pred': y_pred,
            'y_prob': y_prob
        }

    def compare(
        self,
        exp1: str,
        exp2: str,
        confidence_level: float = 0.95
    ) -> Dict[str, StatisticalTestResults]:
        """Compare two experiments."""
        if exp1 not in self.experiments or exp2 not in self.experiments:
            raise ValueError("Experiment not found")

        e1 = self.experiments[exp1]
        e2 = self.experiments[exp2]

        results = {}

        # McNemar's test
        results['mcnemar'] = mcnemar_test(
            e1['y_true'], e1['y_pred'], e2['y_pred'], confidence_level
        )

        return results

    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary of all experiments."""
        summary = {}
        for name, data in self.experiments.items():
            metrics = compute_advanced_metrics(
                data['y_true'],
                data['y_pred'],
                data['y_prob']
            )
            summary[name] = metrics.to_dict()
        return summary
