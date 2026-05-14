"""
FAISS Index Wrapper
غلاف FAISS للبحث السريع
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import os

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("Warning: FAISS not available. Install with: pip install faiss-cpu")


class FAISSIndex:
    """
    FAISS Index Wrapper for efficient similarity search.

    Supports multiple index types:
        - Flat: Exact search (slow but accurate)
        - IVFFlat: Inverted file with flat quantizer (fast approximate)
        - IVFPQ: Inverted file with product quantization (fastest, compressed)
    """

    def __init__(
        self,
        dim: int,
        index_type: str = 'IVFFlat',
        nlist: int = 100,
        nprobe: int = 10,
        m: int = 8,  # For PQ
        use_gpu: bool = False
    ):
        """
        Args:
            dim: Feature dimension
            index_type: 'Flat', 'IVFFlat', or 'IVFPQ'
            nlist: Number of clusters for IVF
            nprobe: Number of clusters to search
            m: Number of subquantizers for PQ
            use_gpu: Whether to use GPU acceleration
        """
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is not installed")

        self.dim = dim
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.use_gpu = use_gpu
        self.is_trained = False

        # Create index
        self.index = self._create_index(index_type, dim, nlist, m)

        # Move to GPU if requested
        if use_gpu and faiss.get_num_gpus() > 0:
            self.index = faiss.index_cpu_to_gpu(
                faiss.StandardGpuResources(),
                0,
                self.index
            )

        # Storage for metadata
        self.metadata: Dict[int, dict] = {}
        self.labels: List[int] = []

    def _create_index(
        self,
        index_type: str,
        dim: int,
        nlist: int,
        m: int
    ) -> 'faiss.Index':
        """Create FAISS index based on type."""
        if index_type == 'Flat':
            return faiss.IndexFlatL2(dim)

        elif index_type == 'IVFFlat':
            quantizer = faiss.IndexFlatL2(dim)
            return faiss.IndexIVFFlat(quantizer, dim, nlist)

        elif index_type == 'IVFPQ':
            quantizer = faiss.IndexFlatL2(dim)
            return faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8)

        else:
            raise ValueError(f"Unknown index type: {index_type}")

    def train(self, vectors: np.ndarray):
        """
        Train the index (required for IVF-based indices).

        Args:
            vectors: Training vectors (N, dim)
        """
        if self.index_type == 'Flat':
            self.is_trained = True
            return

        vectors = np.ascontiguousarray(vectors.astype(np.float32))
        self.index.train(vectors)
        self.is_trained = True

    def add(
        self,
        vectors: np.ndarray,
        labels: Optional[List[int]] = None,
        metadata: Optional[List[dict]] = None
    ):
        """
        Add vectors to the index.

        Args:
            vectors: Vectors to add (N, dim)
            labels: Optional class labels
            metadata: Optional metadata for each vector
        """
        if not self.is_trained and self.index_type != 'Flat':
            raise RuntimeError("Index must be trained before adding vectors")

        vectors = np.ascontiguousarray(vectors.astype(np.float32))
        start_idx = self.index.ntotal

        self.index.add(vectors)

        # Store labels and metadata
        if labels is not None:
            self.labels.extend(labels)

        if metadata is not None:
            for i, meta in enumerate(metadata):
                self.metadata[start_idx + i] = meta

    def search(
        self,
        query: np.ndarray,
        k: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for k nearest neighbors.

        Args:
            query: Query vectors (N, dim)
            k: Number of neighbors

        Returns:
            distances: Distance to each neighbor (N, k)
            indices: Index of each neighbor (N, k)
        """
        if self.index_type != 'Flat':
            self.index.nprobe = self.nprobe

        query = np.ascontiguousarray(query.astype(np.float32))
        distances, indices = self.index.search(query, k)

        return distances, indices

    def search_with_metadata(
        self,
        query: np.ndarray,
        k: int = 10
    ) -> List[List[dict]]:
        """
        Search and return results with metadata.

        Args:
            query: Query vectors
            k: Number of neighbors

        Returns:
            List of search results with metadata
        """
        distances, indices = self.search(query, k)

        results = []
        for i in range(len(query)):
            query_results = []
            for j in range(k):
                idx = int(indices[i, j])
                if idx >= 0:  # Valid index
                    result = {
                        'index': idx,
                        'distance': float(distances[i, j]),
                        'label': self.labels[idx] if idx < len(self.labels) else None,
                        'metadata': self.metadata.get(idx, {})
                    }
                    query_results.append(result)
            results.append(query_results)

        return results

    def save(self, path: str):
        """Save index to disk."""
        faiss.write_index(
            faiss.index_gpu_to_cpu(self.index) if self.use_gpu else self.index,
            path
        )

        # Save metadata
        import pickle
        meta_path = path + '.meta'
        with open(meta_path, 'wb') as f:
            pickle.dump({
                'labels': self.labels,
                'metadata': self.metadata,
                'config': {
                    'dim': self.dim,
                    'index_type': self.index_type,
                    'nlist': self.nlist,
                    'nprobe': self.nprobe
                }
            }, f)

    def load(self, path: str):
        """Load index from disk."""
        self.index = faiss.read_index(path)
        self.is_trained = True

        if self.use_gpu and faiss.get_num_gpus() > 0:
            self.index = faiss.index_cpu_to_gpu(
                faiss.StandardGpuResources(),
                0,
                self.index
            )

        # Load metadata
        import pickle
        meta_path = path + '.meta'
        if os.path.exists(meta_path):
            with open(meta_path, 'rb') as f:
                data = pickle.load(f)
                self.labels = data['labels']
                self.metadata = data['metadata']

    @property
    def size(self) -> int:
        """Number of vectors in index."""
        return self.index.ntotal

    def clear(self):
        """Clear the index."""
        self.index.reset()
        self.labels.clear()
        self.metadata.clear()
        self.is_trained = False
