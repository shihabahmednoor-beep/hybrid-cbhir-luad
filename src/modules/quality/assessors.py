"""
Quality Assessors
مقيّمات الجودة

Individual quality assessment modules for:
1. Sharpness
2. Contrast
3. Brightness
4. Noise
5. Artifacts
6. Diagnostic Quality
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharpnessAssessor(nn.Module):
    """
    Sharpness Assessment

    Evaluates image clarity using edge detection and gradient analysis.
    Higher scores indicate sharper, more focused images.
    """

    def __init__(self, in_channels: int = 512):
        super().__init__()

        # Edge detection (Laplacian-like)
        self.edge_conv = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)

        # Gradient magnitude estimation
        self.grad_x = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.grad_y = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)

        # Score prediction
        # Combined: 32 (edges) + 16 (gradients) = 48 channels
        self.score_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Edge features
        edges = F.relu(self.edge_conv(x))

        # Gradient magnitude
        grad_x = self.grad_x(x)
        grad_y = self.grad_y(x)
        gradients = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)

        # Combine and score
        combined = torch.cat([edges, gradients], dim=1)
        score = self.score_net(combined)

        return score


class ContrastAssessor(nn.Module):
    """
    Contrast Assessment

    Evaluates image contrast using local and global statistics.
    Optimal contrast improves feature visibility.
    """

    def __init__(self, in_channels: int = 512):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU()
        )

        self.score_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local contrast features
        features = self.conv(x)

        # Global contrast modulation (scalar per batch)
        global_std = torch.std(x, dim=(1, 2, 3), keepdim=True)
        features = features * global_std

        score = self.score_net(features)
        return score


class BrightnessAssessor(nn.Module):
    """
    Brightness Assessment

    Evaluates if image brightness is appropriate for analysis.
    Both too dark and too bright images are penalized.
    """

    def __init__(self, in_channels: int = 512):
        super().__init__()

        self.analyzer = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        self.score_net = nn.Sequential(
            nn.Linear(16, 8),
            nn.GELU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mean brightness (normalized across all dims)
        mean_brightness = x.mean(dim=(1, 2, 3), keepdim=True)

        # Deviation from optimal (0.5)
        brightness_deviation = torch.abs(mean_brightness - 0.5)

        # Feature-based score
        features = self.analyzer(x)
        base_score = self.score_net(features)

        # Penalize extreme brightness
        brightness_penalty = 1 - brightness_deviation.view(-1, 1)
        score = base_score * 0.7 + brightness_penalty * 0.3

        return score


class NoiseAssessor(nn.Module):
    """
    Noise Assessment

    Detects noise levels using high-frequency analysis.
    Lower noise results in higher quality scores.
    """

    def __init__(self, in_channels: int = 512):
        super().__init__()

        # High-pass filter for noise detection
        self.high_pass = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)

        # Noise estimation network
        self.noise_estimator = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(16 * 16, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # High-frequency features (likely noise)
        hp_features = F.relu(self.high_pass(x))

        # Estimate noise level
        noise_level = self.noise_estimator(hp_features)

        # Invert: low noise = high quality
        quality_score = 1 - noise_level * 0.5

        return quality_score


class ArtifactDetector(nn.Module):
    """
    Artifact Detection

    Detects imaging artifacts that may affect diagnosis.
    Artifacts include motion blur, compression artifacts, etc.
    """

    def __init__(self, in_channels: int = 512):
        super().__init__()

        self.detector = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU()
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 8),
            nn.GELU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.detector(x)
        artifact_prob = self.classifier(features)

        # No artifacts = high quality
        quality_score = 1 - artifact_prob

        return quality_score


class DiagnosticQualityAssessor(nn.Module):
    """
    Diagnostic Quality Assessment

    Overall assessment of image suitability for diagnosis.
    Uses global features to evaluate diagnostic value.
    """

    def __init__(self, in_features: int = 2048, hidden_dim: int = 256):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
