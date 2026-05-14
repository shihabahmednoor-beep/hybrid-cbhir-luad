"""
Training Configuration
إعدادات التدريب
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class TrainingConfig:
    """Training Configuration"""

    # Basic training
    num_epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01

    # Image settings
    image_size: Tuple[int, int] = (224, 224)
    in_channels: int = 3

    # Data loading
    num_workers: int = 4
    pin_memory: bool = True
    val_split: float = 0.2

    # Optimization
    optimizer: str = 'adamw'  # 'adam', 'adamw', 'sgd'
    scheduler: str = 'cosine'  # 'cosine', 'step', 'plateau'
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Mixed precision
    use_amp: bool = True

    # Regularization
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    use_mixup: bool = False
    use_cutmix: bool = False

    # Checkpointing
    save_frequency: int = 5
    save_best_only: bool = True
    early_stopping_patience: int = 10

    # Logging
    log_frequency: int = 10
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: str = 'medical-image-analysis'

    # Reproducibility
    seed: int = 42
    deterministic: bool = True


@dataclass
class AugmentationConfig:
    """Data Augmentation Configuration"""

    # Geometric
    horizontal_flip: bool = True
    vertical_flip: bool = True
    rotation_degrees: int = 15
    scale_range: Tuple[float, float] = (0.8, 1.2)

    # Color
    brightness: float = 0.1
    contrast: float = 0.1
    saturation: float = 0.1
    hue: float = 0.05

    # Advanced
    random_erasing: bool = False
    erasing_prob: float = 0.25
    gaussian_blur: bool = False
    blur_kernel: int = 5

    # Normalization
    mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class LossConfig:
    """Loss Function Configuration"""

    # Classification loss
    classification_weight: float = 1.0
    use_focal_loss: bool = False
    focal_gamma: float = 2.0

    # Contrastive loss
    use_triplet_loss: bool = True
    triplet_weight: float = 0.5
    triplet_margin: float = 0.3

    # Quality loss
    use_quality_loss: bool = True
    quality_weight: float = 0.1

    # Feature regularization
    use_feature_reg: bool = False
    feature_reg_weight: float = 0.01


def get_default_train_config() -> TrainingConfig:
    """Get default training configuration"""
    return TrainingConfig()


def get_fast_train_config() -> TrainingConfig:
    """Get fast training configuration for testing"""
    return TrainingConfig(
        num_epochs=10,
        batch_size=8,
        num_workers=0,
        use_amp=False,
        save_frequency=5,
        log_frequency=5
    )


def get_gpu_train_config(gpu_memory_gb: float = 8.0) -> TrainingConfig:
    """Get training configuration based on GPU memory"""
    if gpu_memory_gb < 4:
        batch_size = 4
    elif gpu_memory_gb < 8:
        batch_size = 8
    elif gpu_memory_gb < 12:
        batch_size = 16
    else:
        batch_size = 32

    return TrainingConfig(
        batch_size=batch_size,
        use_amp=True,
        num_workers=4,
        pin_memory=True
    )
