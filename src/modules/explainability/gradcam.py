"""
Grad-CAM Implementation
تنفيذ Grad-CAM

Gradient-weighted Class Activation Mapping for visual explanations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np


class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping

    Produces visual explanations for CNN decisions by highlighting
    important regions in the input image.

    Reference:
        Selvaraju et al. "Grad-CAM: Visual Explanations from Deep Networks
        via Gradient-based Localization" (ICCV 2017)
    """

    def __init__(self, model: nn.Module, target_layer: str):
        """
        Args:
            model: The model to explain
            target_layer: Name of the layer to compute Grad-CAM for
        """
        self.model = model
        self.target_layer = target_layer

        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None

        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""
        def get_layer(model, name):
            """Get layer by name (supports nested modules)."""
            parts = name.split('.')
            layer = model
            for part in parts:
                if part.isdigit():
                    layer = layer[int(part)]
                else:
                    layer = getattr(layer, part)
            return layer

        target = get_layer(self.model, self.target_layer)

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target.register_forward_hook(forward_hook)
        target.register_full_backward_hook(backward_hook)

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Grad-CAM for input.

        Args:
            input_tensor: Input image (1, C, H, W)
            target_class: Target class index (uses predicted if None)

        Returns:
            cam: Grad-CAM heatmap (H, W)
            prediction: Model prediction
        """
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)
        logits = output['logits']

        # Get target class
        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        # Zero gradients
        self.model.zero_grad()

        # Backward pass for target class
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1
        logits.backward(gradient=one_hot)

        # Compute Grad-CAM
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # Resize to input size
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode='bilinear',
            align_corners=False
        )

        # Move to CPU and detach before returning (prevent CUDA GC crash)
        cam_cpu = cam.squeeze().detach().cpu()
        logits_cpu = logits.detach().cpu()

        # Cleanup CUDA tensors
        self.gradients = None
        self.activations = None
        del cam, weights

        return cam_cpu, logits_cpu

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        colormap: str = 'jet'
    ) -> np.ndarray:
        """
        Generate colored heatmap overlay.

        Args:
            input_tensor: Input image
            target_class: Target class
            colormap: Matplotlib colormap name

        Returns:
            Colored heatmap as numpy array (H, W, 3)
        """
        import matplotlib.pyplot as plt

        cam, _ = self(input_tensor, target_class)
        cam_np = cam.cpu().numpy()

        # Apply colormap
        cmap = plt.get_cmap(colormap)
        heatmap = cmap(cam_np)[:, :, :3]

        return (heatmap * 255).astype(np.uint8)

    def overlay_on_image(
        self,
        input_tensor: torch.Tensor,
        original_image: np.ndarray,
        target_class: Optional[int] = None,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Overlay Grad-CAM heatmap on original image.

        Args:
            input_tensor: Preprocessed input
            original_image: Original image (H, W, 3) in range [0, 255]
            target_class: Target class
            alpha: Overlay transparency

        Returns:
            Overlay image as numpy array
        """
        heatmap = self.generate_heatmap(input_tensor, target_class)

        # Resize heatmap to match original image
        from PIL import Image
        heatmap_pil = Image.fromarray(heatmap)
        heatmap_resized = np.array(
            heatmap_pil.resize((original_image.shape[1], original_image.shape[0]))
        )

        # Blend
        overlay = (alpha * heatmap_resized + (1 - alpha) * original_image).astype(np.uint8)

        return overlay


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++: Improved Grad-CAM

    Uses pixel-wise weighting of gradients for better localization.

    Reference:
        Chattopadhyay et al. "Grad-CAM++: Improved Visual Explanations for
        Deep Convolutional Networks" (WACV 2018)
    """

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Grad-CAM++ for input."""
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)
        logits = output['logits']

        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        # Zero gradients
        self.model.zero_grad()

        # Backward pass
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1
        logits.backward(gradient=one_hot, retain_graph=True)

        # Grad-CAM++ weights
        grads = self.gradients
        acts = self.activations

        # Second and third order gradients approximation
        alpha_num = grads.pow(2)
        alpha_denom = 2 * grads.pow(2) + (acts * grads.pow(3)).sum(dim=(2, 3), keepdim=True)
        alpha = alpha_num / (alpha_denom + 1e-8)

        # Weighted gradients
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)

        # Compute CAM
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # Resize
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode='bilinear',
            align_corners=False
        )

        return cam.squeeze(), logits
