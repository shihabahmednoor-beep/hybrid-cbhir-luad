"""
Quality Assessment Module
وحدة تقييم الجودة الرئيسية

Combines all 6 quality criteria into a unified assessment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from .assessors import (
    SharpnessAssessor,
    ContrastAssessor,
    BrightnessAssessor,
    NoiseAssessor,
    ArtifactDetector,
    DiagnosticQualityAssessor
)


class QualityAssessmentModule(nn.Module):
    """
    Quality Assessment Module

    Evaluates medical image quality across 6 criteria:
        1. Sharpness - Image clarity and focus
        2. Contrast - Dynamic range and visibility
        3. Brightness - Appropriate exposure level
        4. Noise Level - Signal-to-noise ratio
        5. Artifact Presence - Detection of imaging artifacts
        6. Diagnostic Quality - Overall suitability for diagnosis

    Each criterion produces a score from 0 to 1.
    """

    def __init__(
        self,
        in_channels: int = 512,
        feature_dim: int = 2048,
        hidden_dim: int = 128,
        quality_threshold: float = 0.5
    ):
        super().__init__()

        # Individual assessors
        self.sharpness = SharpnessAssessor(in_channels)
        self.contrast = ContrastAssessor(in_channels)
        self.brightness = BrightnessAssessor(in_channels)
        self.noise = NoiseAssessor(in_channels)
        self.artifacts = ArtifactDetector(in_channels)
        self.diagnostic = DiagnosticQualityAssessor(feature_dim, hidden_dim)

        # Learnable weights for combining scores
        self.criterion_weights = nn.Parameter(torch.ones(6) / 6)

        self.quality_threshold = quality_threshold
        self.criterion_names = [
            'sharpness', 'contrast', 'brightness',
            'noise', 'artifacts', 'diagnostic'
        ]

    def forward(
        self,
        features: torch.Tensor,
        global_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Assess quality of input features.

        Args:
            features: Spatial features from backbone (B, C, H, W)
            global_features: Global feature vector (B, D)

        Returns:
            Dictionary with individual and overall quality scores
        """
        # Individual criterion scores
        sharpness_score = self.sharpness(features)
        contrast_score = self.contrast(features)
        brightness_score = self.brightness(features)
        noise_score = self.noise(features)
        artifact_score = self.artifacts(features)
        diagnostic_score = self.diagnostic(global_features)

        # Stack all scores
        all_scores = torch.cat([
            sharpness_score,
            contrast_score,
            brightness_score,
            noise_score,
            artifact_score,
            diagnostic_score
        ], dim=1)  # (B, 6)

        # Weighted overall score
        weights = F.softmax(self.criterion_weights, dim=0)
        overall_score = (all_scores * weights).sum(dim=1, keepdim=True)

        # Quality pass/fail
        quality_pass = (overall_score >= self.quality_threshold).float()

        return {
            'sharpness': sharpness_score,
            'contrast': contrast_score,
            'brightness': brightness_score,
            'noise': noise_score,
            'artifacts': artifact_score,
            'diagnostic': diagnostic_score,
            'all_scores': all_scores,
            'overall': overall_score,
            'quality_pass': quality_pass,
            'weights': weights
        }

    def get_quality_report(
        self,
        features: torch.Tensor,
        global_features: torch.Tensor
    ) -> Dict[str, float]:
        """
        Generate a human-readable quality report.

        Args:
            features: Spatial features (1, C, H, W)
            global_features: Global features (1, D)

        Returns:
            Dictionary with quality scores and assessment
        """
        with torch.no_grad():
            output = self.forward(features, global_features)

            report = {
                'overall_score': output['overall'].item(),
                'quality_pass': bool(output['quality_pass'].item()),
                'threshold': self.quality_threshold,
                'criteria': {}
            }

            for i, name in enumerate(self.criterion_names):
                score = output['all_scores'][0, i].item()
                weight = output['weights'][i].item()
                report['criteria'][name] = {
                    'score': score,
                    'weight': weight,
                    'status': 'good' if score >= 0.5 else 'poor'
                }

        return report

    def get_worst_criteria(
        self,
        output: Dict[str, torch.Tensor],
        n: int = 3
    ) -> list:
        """Get the n worst performing criteria."""
        scores = output['all_scores'][0].cpu().numpy()
        indices = scores.argsort()[:n]
        return [
            (self.criterion_names[i], float(scores[i]))
            for i in indices
        ]
