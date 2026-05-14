"""
Model Configuration
إعدادات النموذج
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class BackboneConfig:
    """ConvNeXt V2 Backbone Configuration"""
    in_channels: int = 3
    base_channels: int = 64
    num_stages: int = 4
    depths: List[int] = field(default_factory=lambda: [2, 2, 6, 2])
    drop_path_rate: float = 0.1
    use_attention: bool = True
    attention_type: str = 'cbam'  # 'cbam', 'se', 'eca'


@dataclass
class NeckConfig:
    """Adaptive Weighted Fusion Neck Configuration"""
    in_channels_list: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    out_channels: int = 256
    fusion_type: str = 'adaptive'  # 'adaptive', 'concat', 'add'


@dataclass
class HeadConfig:
    """Hybrid Representation Head Configuration"""
    in_channels: int = 256
    global_dim: int = 2048
    spatial_dim: int = 16384
    attention_dim: int = 64
    dropout: float = 0.1

    @property
    def total_dim(self) -> int:
        return self.global_dim + self.spatial_dim + self.attention_dim


@dataclass
class SearchConfig:
    """Hierarchical Search Configuration"""
    feature_dim: int = 18496
    num_levels: int = 4
    level_dims: List[int] = field(default_factory=lambda: [512, 1024, 2048, 18496])
    index_type: str = 'IVFFlat'  # 'Flat', 'IVFFlat', 'IVFPQ'
    nlist: int = 100
    nprobe: int = 10
    top_k: int = 10


@dataclass
class QualityConfig:
    """Quality Assessment Configuration"""
    in_channels: int = 512
    feature_dim: int = 2048
    hidden_dim: int = 128
    quality_threshold: float = 0.5
    criteria: List[str] = field(default_factory=lambda: [
        'sharpness', 'contrast', 'brightness',
        'noise', 'artifacts', 'diagnostic'
    ])


@dataclass
class ExplainabilityConfig:
    """Explainability Module Configuration"""
    enabled: bool = True
    methods: List[str] = field(default_factory=lambda: [
        'gradcam', 'attention', 'shap', 'feature_viz'
    ])
    gradcam_layer: str = 'backbone.stages.3'


@dataclass
class LearningConfig:
    """Continuous Learning Configuration"""
    enabled: bool = True
    hard_negative_mining: bool = True
    meta_learning: bool = True
    active_learning: bool = True
    knowledge_distillation: bool = False

    # Hard negative mining
    margin: float = 0.3
    num_hard_negatives: int = 5

    # Meta-learning (MAML)
    inner_lr: float = 0.01
    num_inner_steps: int = 5

    # Active learning
    uncertainty_threshold: float = 0.5


@dataclass
class ModelConfig:
    """Complete Model Configuration"""
    num_classes: int = 5
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    neck: NeckConfig = field(default_factory=NeckConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)

    def __post_init__(self):
        # Ensure dimensions match
        self.search.feature_dim = self.head.total_dim
        self.search.level_dims[-1] = self.head.total_dim


def get_default_config(num_classes: int = 5) -> ModelConfig:
    """Get default model configuration"""
    return ModelConfig(num_classes=num_classes)


def get_lightweight_config(num_classes: int = 5) -> ModelConfig:
    """Get lightweight configuration for faster training"""
    return ModelConfig(
        num_classes=num_classes,
        backbone=BackboneConfig(
            base_channels=32,
            depths=[1, 1, 2, 1],
            use_attention=False
        ),
        neck=NeckConfig(
            in_channels_list=[32, 64, 128, 256],
            out_channels=128
        ),
        head=HeadConfig(
            in_channels=128,
            global_dim=512,
            spatial_dim=2048,
            attention_dim=32
        ),
        search=SearchConfig(num_levels=2),
        explainability=ExplainabilityConfig(enabled=False),
        learning=LearningConfig(enabled=False)
    )
