"""
Attention Visualization
تصور خرائط الانتباه
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import numpy as np


class AttentionVisualizer:
    """
    Attention Map Visualizer

    Extracts and visualizes attention maps from the model.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.attention_maps: List[torch.Tensor] = []

        self._register_hooks()

    def _register_hooks(self):
        """Register hooks to capture attention maps."""
        def hook_fn(module, input, output):
            # Capture attention weights if available
            if hasattr(module, 'attention_weights'):
                self.attention_maps.append(module.attention_weights.detach())
            elif isinstance(output, tuple) and len(output) > 1:
                # Some attention modules return (output, attention_weights)
                self.attention_maps.append(output[1].detach())

        # Register on attention modules
        for name, module in self.model.named_modules():
            if 'attention' in name.lower():
                module.register_forward_hook(hook_fn)

    def get_attention_maps(
        self,
        input_tensor: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Get attention maps from model forward pass.

        Args:
            input_tensor: Input image (B, C, H, W)

        Returns:
            Dictionary with attention maps at different levels
        """
        self.attention_maps.clear()

        with torch.no_grad():
            output = self.model(input_tensor, return_features=True)

        # Get attention map from head
        attention_map = output.get('attention_map', None)

        result = {
            'head_attention': attention_map,
            'intermediate': self.attention_maps.copy()
        }

        return result

    def visualize_attention(
        self,
        input_tensor: torch.Tensor,
        original_image: Optional[np.ndarray] = None,
        alpha: float = 0.5
    ) -> Dict[str, np.ndarray]:
        """
        Visualize attention maps.

        Args:
            input_tensor: Input image
            original_image: Original image for overlay
            alpha: Overlay transparency

        Returns:
            Dictionary with visualization arrays
        """
        maps = self.get_attention_maps(input_tensor)

        visualizations = {}

        # Process head attention
        if maps['head_attention'] is not None:
            attn = maps['head_attention'][0, 0]  # (H, W)

            # Normalize
            attn = attn - attn.min()
            attn = attn / (attn.max() + 1e-8)

            # Resize to input size
            attn_resized = F.interpolate(
                attn.unsqueeze(0).unsqueeze(0),
                size=input_tensor.shape[2:],
                mode='bilinear',
                align_corners=False
            ).squeeze().cpu().numpy()

            visualizations['head_attention'] = attn_resized

            # Overlay on original if provided
            if original_image is not None:
                overlay = self._create_overlay(attn_resized, original_image, alpha)
                visualizations['head_attention_overlay'] = overlay

        return visualizations

    def _create_overlay(
        self,
        attention: np.ndarray,
        image: np.ndarray,
        alpha: float
    ) -> np.ndarray:
        """Create attention overlay on image."""
        import matplotlib.pyplot as plt
        from PIL import Image

        # Apply colormap
        cmap = plt.get_cmap('jet')
        heatmap = cmap(attention)[:, :, :3]
        heatmap = (heatmap * 255).astype(np.uint8)

        # Resize to match image
        heatmap_pil = Image.fromarray(heatmap)
        heatmap_resized = np.array(
            heatmap_pil.resize((image.shape[1], image.shape[0]))
        )

        # Blend
        overlay = (alpha * heatmap_resized + (1 - alpha) * image).astype(np.uint8)

        return overlay

    def get_important_regions(
        self,
        attention: np.ndarray,
        threshold: float = 0.5,
        min_area: int = 100
    ) -> List[Dict]:
        """
        Extract important regions from attention map.

        Args:
            attention: Attention map (H, W)
            threshold: Attention threshold
            min_area: Minimum region area

        Returns:
            List of region dictionaries with bounding boxes
        """
        import cv2

        # Threshold attention
        binary = (attention > threshold).astype(np.uint8)

        # Find contours
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(contour)
                regions.append({
                    'bbox': (x, y, w, h),
                    'area': area,
                    'center': (x + w // 2, y + h // 2),
                    'mean_attention': attention[y:y+h, x:x+w].mean()
                })

        # Sort by attention
        regions.sort(key=lambda r: r['mean_attention'], reverse=True)

        return regions
