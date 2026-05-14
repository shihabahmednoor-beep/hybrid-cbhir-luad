"""
Search Module
وحدة البحث

Includes:
- Hierarchical Search (4-Level)
- FAISS Index
- Partial Image Retrieval (ROI, Patch, Attention-based)
"""

from .hierarchical import HierarchicalSearch
from .faiss_index import FAISSIndex
from .partial_retrieval import (
    PartialImageRetrieval,
    ROIExtractor,
    PatchExtractor,
    AttentionGuidedRetrieval,
    MultiScaleRetrieval
)

__all__ = [
    'HierarchicalSearch',
    'FAISSIndex',
    'PartialImageRetrieval',
    'ROIExtractor',
    'PatchExtractor',
    'AttentionGuidedRetrieval',
    'MultiScaleRetrieval'
]
