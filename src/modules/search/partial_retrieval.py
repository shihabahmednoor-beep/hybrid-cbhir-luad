"""
Partial Image Retrieval Module
وحدة استرجاع الصور الجزئي

Supports:
1. ROI-based Retrieval - استرجاع بمنطقة محددة
2. Patch-based Retrieval - استرجاع بالمربعات
3. Attention-guided Retrieval - استرجاع بالمناطق المهمة
4. Multi-scale Retrieval - استرجاع متعدد الأحجام
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class RetrievalResult:
    """Result of a retrieval query"""
    indices: List[int]
    distances: List[float]
    similarities: List[float]
    labels: List[int]
    metadata: List[dict]
    query_type: str  # 'whole', 'roi', 'patch', 'attention'


class ROIExtractor(nn.Module):
    """
    Region of Interest (ROI) Feature Extractor

    Extracts features from a specified region of the image.
    """

    def __init__(self, feature_extractor: nn.Module):
        """
        Args:
            feature_extractor: The main model for feature extraction
        """
        super().__init__()
        self.feature_extractor = feature_extractor

    def extract_roi_features(
        self,
        image: torch.Tensor,
        bbox: Tuple[int, int, int, int],
        output_size: Tuple[int, int] = (224, 224)
    ) -> torch.Tensor:
        """
        Extract features from a region of interest.

        Args:
            image: Input image (B, C, H, W)
            bbox: Bounding box (x1, y1, x2, y2)
            output_size: Size to resize ROI

        Returns:
            Feature vector for the ROI
        """
        x1, y1, x2, y2 = bbox

        # Crop ROI
        roi = image[:, :, y1:y2, x1:x2]

        # Resize to standard size
        roi_resized = F.interpolate(
            roi, size=output_size, mode='bilinear', align_corners=False
        )

        # Extract features
        with torch.no_grad():
            features = self.feature_extractor.get_features(roi_resized)

        return features

    def extract_multiple_rois(
        self,
        image: torch.Tensor,
        bboxes: List[Tuple[int, int, int, int]]
    ) -> torch.Tensor:
        """
        Extract features from multiple ROIs.

        Args:
            image: Input image
            bboxes: List of bounding boxes

        Returns:
            Stacked feature vectors (N, D)
        """
        features = []
        for bbox in bboxes:
            feat = self.extract_roi_features(image, bbox)
            features.append(feat)

        return torch.cat(features, dim=0)


class PatchExtractor(nn.Module):
    """
    Patch-based Feature Extractor

    Divides image into patches and extracts features from each.
    Useful for tissue-level matching in histopathology.
    """

    def __init__(
        self,
        feature_extractor: nn.Module,
        patch_size: int = 64,
        stride: int = 32,
        min_tissue_ratio: float = 0.5
    ):
        """
        Args:
            feature_extractor: Model for feature extraction
            patch_size: Size of each patch
            stride: Stride between patches
            min_tissue_ratio: Minimum tissue ratio to consider patch
        """
        super().__init__()
        self.feature_extractor = feature_extractor
        self.patch_size = patch_size
        self.stride = stride
        self.min_tissue_ratio = min_tissue_ratio

    def extract_patches(
        self,
        image: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Extract all patches from image.

        Args:
            image: Input image (B, C, H, W)

        Returns:
            patches: Tensor of patches (N, C, patch_size, patch_size)
            positions: List of (x, y) positions
        """
        B, C, H, W = image.shape
        patches = []
        positions = []

        for y in range(0, H - self.patch_size + 1, self.stride):
            for x in range(0, W - self.patch_size + 1, self.stride):
                patch = image[:, :, y:y+self.patch_size, x:x+self.patch_size]

                # Check if patch has enough content (not empty/background)
                if self._is_valid_patch(patch):
                    patches.append(patch)
                    positions.append((x, y))

        if patches:
            patches = torch.cat(patches, dim=0)
        else:
            patches = torch.empty(0, C, self.patch_size, self.patch_size)

        return patches, positions

    def _is_valid_patch(self, patch: torch.Tensor) -> bool:
        """Check if patch contains enough tissue/content."""
        # Simple check based on variance
        variance = patch.var().item()
        return variance > 0.01  # Threshold for non-empty patch

    def extract_patch_features(
        self,
        image: torch.Tensor,
        resize_to: Tuple[int, int] = (224, 224)
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Extract features for all patches.

        Args:
            image: Input image
            resize_to: Size to resize patches before feature extraction

        Returns:
            features: Feature vectors for each patch (N, D)
            positions: Patch positions
        """
        patches, positions = self.extract_patches(image)

        if len(patches) == 0:
            return torch.empty(0), []

        # Resize patches
        patches_resized = F.interpolate(
            patches, size=resize_to, mode='bilinear', align_corners=False
        )

        # Extract features in batches
        features = []
        batch_size = 16

        with torch.no_grad():
            for i in range(0, len(patches_resized), batch_size):
                batch = patches_resized[i:i+batch_size]
                feat = self.feature_extractor.get_features(batch)
                features.append(feat)

        features = torch.cat(features, dim=0)
        return features, positions


class AttentionGuidedRetrieval(nn.Module):
    """
    Attention-Guided Retrieval

    Uses attention maps to focus on important regions automatically.
    """

    def __init__(
        self,
        feature_extractor: nn.Module,
        attention_threshold: float = 0.5,
        top_k_regions: int = 3
    ):
        """
        Args:
            feature_extractor: Model with attention maps
            attention_threshold: Threshold for important regions
            top_k_regions: Number of top regions to use
        """
        super().__init__()
        self.feature_extractor = feature_extractor
        self.attention_threshold = attention_threshold
        self.top_k_regions = top_k_regions

    def get_attention_regions(
        self,
        image: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Tuple[int, int, int, int]]]:
        """
        Get important regions based on attention.

        Args:
            image: Input image (B, C, H, W)

        Returns:
            attention_map: Attention weights
            regions: List of bounding boxes for important regions
        """
        with torch.no_grad():
            outputs = self.feature_extractor(image)
            attention_map = outputs.get('attention_map', None)

        if attention_map is None:
            return None, []

        # Resize attention to image size
        attention_map = F.interpolate(
            attention_map, size=image.shape[2:],
            mode='bilinear', align_corners=False
        )

        # Find important regions
        regions = self._find_attention_regions(attention_map[0, 0])

        return attention_map, regions

    def _find_attention_regions(
        self,
        attention: torch.Tensor
    ) -> List[Tuple[int, int, int, int]]:
        """Find bounding boxes of high-attention regions."""
        # Threshold attention
        binary = (attention > self.attention_threshold).float()

        # Find connected components (simplified)
        regions = []

        # Use simple grid-based approach
        H, W = attention.shape
        grid_size = min(H, W) // 4

        for y in range(0, H, grid_size):
            for x in range(0, W, grid_size):
                region = attention[y:y+grid_size, x:x+grid_size]
                if region.mean() > self.attention_threshold:
                    regions.append((x, y, x+grid_size, y+grid_size))

        # Sort by attention score and take top-k
        regions = sorted(
            regions,
            key=lambda r: attention[r[1]:r[3], r[0]:r[2]].mean(),
            reverse=True
        )[:self.top_k_regions]

        return regions

    def extract_attention_features(
        self,
        image: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int, int, int]]]:
        """
        Extract features from attention-weighted regions.

        Args:
            image: Input image

        Returns:
            global_features: Attention-weighted global features
            region_features: Features from important regions
            regions: Bounding boxes of regions
        """
        attention_map, regions = self.get_attention_regions(image)

        # Get attention-weighted features
        with torch.no_grad():
            outputs = self.feature_extractor(image)
            global_features = outputs['features']

        # Extract region features
        region_features = []
        roi_extractor = ROIExtractor(self.feature_extractor)

        for bbox in regions:
            feat = roi_extractor.extract_roi_features(image, bbox)
            region_features.append(feat)

        if region_features:
            region_features = torch.cat(region_features, dim=0)
        else:
            region_features = torch.empty(0)

        return global_features, region_features, regions


class MultiScaleRetrieval(nn.Module):
    """
    Multi-Scale Retrieval

    Extracts features at multiple scales for robust matching.
    """

    def __init__(
        self,
        feature_extractor: nn.Module,
        scales: List[float] = [0.5, 1.0, 1.5, 2.0]
    ):
        """
        Args:
            feature_extractor: Model for feature extraction
            scales: List of scale factors
        """
        super().__init__()
        self.feature_extractor = feature_extractor
        self.scales = scales

    def extract_multiscale_features(
        self,
        image: torch.Tensor,
        base_size: Tuple[int, int] = (224, 224)
    ) -> Dict[float, torch.Tensor]:
        """
        Extract features at multiple scales.

        Args:
            image: Input image
            base_size: Base size for feature extraction

        Returns:
            Dictionary mapping scale to features
        """
        features = {}

        for scale in self.scales:
            # Compute scaled size
            scaled_size = (int(base_size[0] * scale), int(base_size[1] * scale))

            # Resize image
            scaled_image = F.interpolate(
                image, size=scaled_size, mode='bilinear', align_corners=False
            )

            # Resize back to base size for consistent feature extraction
            scaled_image = F.interpolate(
                scaled_image, size=base_size, mode='bilinear', align_corners=False
            )

            # Extract features
            with torch.no_grad():
                feat = self.feature_extractor.get_features(scaled_image)

            features[scale] = feat

        return features

    def get_aggregated_features(
        self,
        image: torch.Tensor,
        aggregation: str = 'concat'  # 'concat', 'mean', 'max'
    ) -> torch.Tensor:
        """
        Get aggregated multi-scale features.

        Args:
            image: Input image
            aggregation: How to combine features

        Returns:
            Aggregated feature vector
        """
        scale_features = self.extract_multiscale_features(image)
        features_list = list(scale_features.values())

        if aggregation == 'concat':
            return torch.cat(features_list, dim=1)
        elif aggregation == 'mean':
            return torch.stack(features_list).mean(dim=0)
        elif aggregation == 'max':
            return torch.stack(features_list).max(dim=0)[0]
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")


class PartialImageRetrieval:
    """
    Unified Partial Image Retrieval System

    Combines all retrieval methods:
    - Whole image retrieval
    - ROI-based retrieval
    - Patch-based retrieval
    - Attention-guided retrieval
    - Multi-scale retrieval
    """

    def __init__(
        self,
        model: nn.Module,
        search_index,  # HierarchicalSearch or FAISSIndex
        device: torch.device = None
    ):
        """
        Args:
            model: Feature extraction model
            search_index: Search index for retrieval
            device: Computation device
        """
        self.model = model
        self.search_index = search_index
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize extractors
        self.roi_extractor = ROIExtractor(model)
        self.patch_extractor = PatchExtractor(model)
        self.attention_retrieval = AttentionGuidedRetrieval(model)
        self.multiscale_retrieval = MultiScaleRetrieval(model)

    def retrieve_by_whole_image(
        self,
        image: torch.Tensor,
        k: int = 10
    ) -> RetrievalResult:
        """Retrieve using whole image."""
        image = image.to(self.device)

        with torch.no_grad():
            features = self.model.get_features(image)

        results = self.search_index.search_single(features, k)

        return RetrievalResult(
            indices=[r['index'] for r in results],
            distances=[r['distance'] for r in results],
            similarities=[r['similarity'] for r in results],
            labels=[r['label'] for r in results],
            metadata=[r.get('metadata', {}) for r in results],
            query_type='whole'
        )

    def retrieve_by_roi(
        self,
        image: torch.Tensor,
        bbox: Tuple[int, int, int, int],
        k: int = 10
    ) -> RetrievalResult:
        """Retrieve using a region of interest."""
        image = image.to(self.device)

        features = self.roi_extractor.extract_roi_features(image, bbox)
        results = self.search_index.search_single(features, k)

        return RetrievalResult(
            indices=[r['index'] for r in results],
            distances=[r['distance'] for r in results],
            similarities=[r['similarity'] for r in results],
            labels=[r['label'] for r in results],
            metadata=[r.get('metadata', {}) for r in results],
            query_type='roi'
        )

    def retrieve_by_patches(
        self,
        image: torch.Tensor,
        k: int = 10,
        aggregation: str = 'vote'  # 'vote', 'mean_distance'
    ) -> RetrievalResult:
        """Retrieve using patch-based matching."""
        image = image.to(self.device)

        features, positions = self.patch_extractor.extract_patch_features(image)

        if len(features) == 0:
            return RetrievalResult([], [], [], [], [], 'patch')

        # Search for each patch
        all_results = []
        for feat in features:
            results = self.search_index.search_single(feat.unsqueeze(0), k)
            all_results.append(results)

        # Aggregate results
        if aggregation == 'vote':
            return self._aggregate_by_voting(all_results, k)
        else:
            return self._aggregate_by_distance(all_results, k)

    def retrieve_by_attention(
        self,
        image: torch.Tensor,
        k: int = 10
    ) -> RetrievalResult:
        """Retrieve using attention-guided regions."""
        image = image.to(self.device)

        global_feat, region_feats, regions = \
            self.attention_retrieval.extract_attention_features(image)

        # Combine global and region features
        if len(region_feats) > 0:
            combined = torch.cat([global_feat, region_feats.mean(dim=0, keepdim=True)], dim=1)
        else:
            combined = global_feat

        # Use global features for search (matching dimension)
        results = self.search_index.search_single(global_feat, k)

        return RetrievalResult(
            indices=[r['index'] for r in results],
            distances=[r['distance'] for r in results],
            similarities=[r['similarity'] for r in results],
            labels=[r['label'] for r in results],
            metadata=[r.get('metadata', {}) for r in results],
            query_type='attention'
        )

    def _aggregate_by_voting(
        self,
        all_results: List[List[dict]],
        k: int
    ) -> RetrievalResult:
        """Aggregate patch results by voting."""
        vote_count = {}

        for results in all_results:
            for r in results:
                idx = r['index']
                if idx not in vote_count:
                    vote_count[idx] = {
                        'count': 0,
                        'total_distance': 0,
                        'label': r['label'],
                        'metadata': r.get('metadata', {})
                    }
                vote_count[idx]['count'] += 1
                vote_count[idx]['total_distance'] += r['distance']

        # Sort by vote count
        sorted_items = sorted(
            vote_count.items(),
            key=lambda x: (-x[1]['count'], x[1]['total_distance'])
        )[:k]

        return RetrievalResult(
            indices=[item[0] for item in sorted_items],
            distances=[item[1]['total_distance']/item[1]['count'] for item in sorted_items],
            similarities=[1/(1+item[1]['total_distance']/item[1]['count']) for item in sorted_items],
            labels=[item[1]['label'] for item in sorted_items],
            metadata=[item[1]['metadata'] for item in sorted_items],
            query_type='patch'
        )

    def _aggregate_by_distance(
        self,
        all_results: List[List[dict]],
        k: int
    ) -> RetrievalResult:
        """Aggregate patch results by mean distance."""
        distance_sum = {}
        count = {}

        for results in all_results:
            for r in results:
                idx = r['index']
                if idx not in distance_sum:
                    distance_sum[idx] = 0
                    count[idx] = 0
                distance_sum[idx] += r['distance']
                count[idx] += 1

        # Compute mean distances
        mean_distances = {
            idx: distance_sum[idx] / count[idx]
            for idx in distance_sum
        }

        # Sort by mean distance
        sorted_items = sorted(mean_distances.items(), key=lambda x: x[1])[:k]

        return RetrievalResult(
            indices=[item[0] for item in sorted_items],
            distances=[item[1] for item in sorted_items],
            similarities=[1/(1+item[1]) for item in sorted_items],
            labels=[],  # Would need to track labels
            metadata=[],
            query_type='patch'
        )
