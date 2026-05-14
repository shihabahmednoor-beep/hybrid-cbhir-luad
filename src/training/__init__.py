"""
Training Module
وحدة التدريب

Includes:
- Trainer
- Loss functions
- Metrics (ηp, ηw, ηtot)
- Advanced Metrics (Kappa, MCC, ECE, etc.)
- Transfer Learning
"""

from .trainer import Trainer
from .losses import CombinedLoss
from .metrics import (
    compute_metrics,
    compute_eta_metrics,
    compute_retrieval_metrics,
    MedicalImageMetrics,
    RetrievalMetrics,
    ClassificationMetrics,
    MetricTracker
)

# Try importing advanced metrics (optional)
try:
    from .advanced_metrics import (
        AdvancedMetrics,
        compute_advanced_metrics,
        compute_ece,
        StatisticalTestResults,
        mcnemar_test,
        paired_t_test,
        wilcoxon_test,
        compute_confidence_interval,
        bootstrap_confidence_interval,
        MetricsComparator
    )
    _HAS_ADVANCED_METRICS = True
except ImportError:
    _HAS_ADVANCED_METRICS = False

# Try importing transfer learning (optional)
try:
    from .transfer_learning import (
        TransferLearningTrainer,
        TransferLearningMode,
        AccuracyMetrics,
        AccuracyCalculator,
        DomainGeneralizationAnalyzer
    )
    _HAS_TRANSFER_LEARNING = True
except ImportError:
    _HAS_TRANSFER_LEARNING = False

__all__ = [
    # Trainer
    'Trainer',

    # Losses
    'CombinedLoss',

    # Basic Metrics
    'compute_metrics',
    'compute_eta_metrics',
    'compute_retrieval_metrics',
    'MedicalImageMetrics',
    'RetrievalMetrics',
    'ClassificationMetrics',
    'MetricTracker',
]

# Add advanced metrics if available
if _HAS_ADVANCED_METRICS:
    __all__.extend([
        'AdvancedMetrics',
        'compute_advanced_metrics',
        'compute_ece',
        'StatisticalTestResults',
        'mcnemar_test',
        'paired_t_test',
        'wilcoxon_test',
        'compute_confidence_interval',
        'bootstrap_confidence_interval',
        'MetricsComparator',
    ])

# Add transfer learning if available
if _HAS_TRANSFER_LEARNING:
    __all__.extend([
        'TransferLearningTrainer',
        'TransferLearningMode',
        'AccuracyMetrics',
        'AccuracyCalculator',
        'DomainGeneralizationAnalyzer'
    ])
