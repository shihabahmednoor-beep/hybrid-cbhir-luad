"""
Hierarchical Search Module
وحدة البحث الهرمي

4-Level hierarchical search:
    L1: 512-dim (coarse, fast filtering)
    L2: 1,024-dim (medium refinement)
    L3: 2,048-dim (fine matching)
    L4: 18,496-dim (full precision)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Dict, Optional

from .faiss_index import FAISSIndex, FAISS_AVAILABLE


class FeatureProjector(nn.Module):
    """Projects features to different dimensions for hierarchical search."""

    def __init__(self, in_dim: int, out_dims: List[int]):
        super().__init__()

        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU()
            )
            for out_dim in out_dims[:-1]  # Last level uses full features
        ])

        self.out_dims = out_dims

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Project features to all levels."""
        projections = [proj(x) for proj in self.projectors]
        projections.append(x)  # Full features for last level
        return projections


class HierarchicalSearch(nn.Module):
    """
    4-Level Hierarchical Search Module

    Performs coarse-to-fine search for efficient retrieval:
        1. L1 (512-dim): Quick filtering, large candidate set
        2. L2 (1024-dim): Medium refinement
        3. L3 (2048-dim): Fine matching
        4. L4 (18496-dim): Full precision verification

    This approach is much faster than direct full-dimension search
    while maintaining high accuracy.
    """

    def __init__(
        self,
        feature_dim: int = 18496,
        level_dims: List[int] = None,
        level_k: List[int] = None,
        index_type: str = 'IVFFlat',
        nlist: int = 100,
        use_gpu: bool = False
    ):
        """
        Args:
            feature_dim: Full feature dimension
            level_dims: Dimensions for each level [512, 1024, 2048, 18496]
            level_k: Top-k for each level [1000, 100, 50, 10]
            index_type: FAISS index type
            nlist: Number of clusters
            use_gpu: Use GPU for FAISS
        """
        super().__init__()

        if level_dims is None:
            level_dims = [512, 1024, 2048, feature_dim]

        if level_k is None:
            level_k = [1000, 100, 50, 10]

        self.feature_dim = feature_dim
        self.level_dims = level_dims
        self.level_k = level_k
        self.num_levels = len(level_dims)

        # Feature projectors
        self.projector = FeatureProjector(feature_dim, level_dims)

        # FAISS indices for each level
        self.indices: List[Optional[FAISSIndex]] = [None] * self.num_levels
        self.index_type = index_type
        self.nlist = nlist
        self.use_gpu = use_gpu

        # Database storage
        self.database_features: List[List[np.ndarray]] = [[] for _ in range(self.num_levels)]
        self.database_labels: List[int] = []
        self.database_metadata: List[dict] = []

    def _create_indices(self):
        """Create FAISS indices for all levels."""
        if not FAISS_AVAILABLE:
            print("Warning: FAISS not available, search will be slow")
            return

        for i, dim in enumerate(self.level_dims):
            self.indices[i] = FAISSIndex(
                dim=dim,
                index_type=self.index_type,
                nlist=min(self.nlist, len(self.database_labels) // 10 + 1),
                use_gpu=self.use_gpu
            )

    def add_to_database(
        self,
        features: torch.Tensor,
        labels: Optional[List[int]] = None,
        metadata: Optional[List[dict]] = None
    ):
        """
        Add features to the search database.

        Args:
            features: Feature tensor (N, feature_dim)
            labels: Class labels
            metadata: Additional metadata
        """
        with torch.no_grad():
            # Project to all levels
            projections = self.projector(features)

            # Store features
            for level, proj in enumerate(projections):
                self.database_features[level].append(proj.cpu().numpy())

            # Store labels and metadata
            if labels is not None:
                self.database_labels.extend(labels)
            else:
                self.database_labels.extend([-1] * features.shape[0])

            if metadata is not None:
                self.database_metadata.extend(metadata)
            else:
                self.database_metadata.extend([{}] * features.shape[0])

    def build_index(self):
        """Build FAISS indices from stored features."""
        if not FAISS_AVAILABLE:
            return

        self._create_indices()

        for level in range(self.num_levels):
            # Concatenate all features for this level
            all_features = np.concatenate(self.database_features[level], axis=0)

            # Train and add to index
            self.indices[level].train(all_features)
            self.indices[level].add(
                all_features,
                labels=self.database_labels,
                metadata=self.database_metadata
            )

    def search(
        self,
        query: torch.Tensor,
        k: int = 10,
        return_all_levels: bool = False
    ) -> Dict[str, any]:
        """
        Perform hierarchical search.

        Args:
            query: Query features (N, feature_dim)
            k: Final number of results
            return_all_levels: Return results from all levels

        Returns:
            Dictionary with search results
        """
        with torch.no_grad():
            # Project query to all levels
            projections = self.projector(query)

        results = {
            'final_indices': [],
            'final_distances': [],
            'final_labels': []
        }

        if return_all_levels:
            results['level_results'] = []

        # Hierarchical search
        candidate_indices = None

        for level in range(self.num_levels):
            query_proj = projections[level].cpu().numpy()
            k_level = self.level_k[level] if level < self.num_levels - 1 else k

            if self.indices[level] is not None:
                distances, indices = self.indices[level].search(query_proj, k_level)

                if return_all_levels:
                    results['level_results'].append({
                        'level': level + 1,
                        'dim': self.level_dims[level],
                        'k': k_level,
                        'indices': indices,
                        'distances': distances
                    })

                candidate_indices = indices

        # Final results
        if candidate_indices is not None:
            results['final_indices'] = candidate_indices
            results['final_distances'] = distances
            results['final_labels'] = [
                [self.database_labels[idx] for idx in row if idx >= 0]
                for row in candidate_indices
            ]

        return results

    def search_single(
        self,
        query: torch.Tensor,
        k: int = 10
    ) -> List[Dict]:
        """
        Search for a single query and return formatted results.

        Args:
            query: Single query feature (1, feature_dim) or (feature_dim,)
            k: Number of results

        Returns:
            List of result dictionaries
        """
        if query.dim() == 1:
            query = query.unsqueeze(0)

        search_results = self.search(query, k)

        results = []
        indices = search_results['final_indices'][0]
        distances = search_results['final_distances'][0]

        for idx, dist in zip(indices, distances):
            if idx >= 0:
                results.append({
                    'index': int(idx),
                    'distance': float(dist),
                    'similarity': 1.0 / (1.0 + float(dist)),
                    'label': self.database_labels[idx],
                    'metadata': self.database_metadata[idx] if idx < len(self.database_metadata) else {}
                })

        return results

    def save(self, path: str):
        """Save search module to disk."""
        import pickle

        # Save projector weights
        torch.save(self.projector.state_dict(), f"{path}_projector.pth")

        # Save indices
        for i, index in enumerate(self.indices):
            if index is not None:
                index.save(f"{path}_index_L{i+1}")

        # Save metadata
        with open(f"{path}_meta.pkl", 'wb') as f:
            pickle.dump({
                'database_labels': self.database_labels,
                'database_metadata': self.database_metadata,
                'config': {
                    'feature_dim': self.feature_dim,
                    'level_dims': self.level_dims,
                    'level_k': self.level_k
                }
            }, f)

    def load(self, path: str):
        """Load search module from disk."""
        import pickle

        # Load projector weights
        self.projector.load_state_dict(
            torch.load(f"{path}_projector.pth", map_location='cpu')
        )

        # Load metadata first
        with open(f"{path}_meta.pkl", 'rb') as f:
            data = pickle.load(f)
            self.database_labels = data['database_labels']
            self.database_metadata = data['database_metadata']

        # Load indices
        self._create_indices()
        for i, index in enumerate(self.indices):
            if index is not None:
                index.load(f"{path}_index_L{i+1}")

    @property
    def database_size(self) -> int:
        """Number of items in database."""
        return len(self.database_labels)
