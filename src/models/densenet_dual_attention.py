"""Modules 3 & 5: Pretrained DenseNet121 backbone + Dual Attention + Dual Prediction Heads."""

from typing import Any, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import DenseNet121_Weights, densenet121

from .attention import DualAttentionModule


class DenseNet121DualAttention(nn.Module):
    """
    Proposed Architecture:
      DenseNet121 Backbone -> Spatial & Channel Attention + Fusion
      -> Shared Pooled Representation -> (Classification Head, Severity Regression Head)
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        attention_type: str = "dual",
        attention_fusion: str = "parallel_residual",
        reduction_ratio: int = 16,
        spatial_kernel_size: int = 7,
        dropout: float = 0.3,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = densenet121(weights=weights)

        # Preserve pretrained DenseNet121 convolutional feature extractor (output: [B, 1024, 7, 7])
        self.features = backbone.features
        self.feature_dim = backbone.classifier.in_features  # 1024

        # Module 4: Spatial and Channel Attention
        self.attention = DualAttentionModule(
            in_channels=self.feature_dim,
            attention_type=attention_type,
            fusion_mode=attention_fusion,
            reduction_ratio=reduction_ratio,
            spatial_kernel_size=spatial_kernel_size,
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.shared_dropout = nn.Dropout(p=dropout)

        # Module 5A: Disease Classification Head
        self.classification_head = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        # Module 5B: Continuous Severity Regression Head
        self.severity_head = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        # DenseNet121 feature extraction
        feat_map = self.features(x)
        feat_map = F.relu(feat_map, inplace=False)

        # Spatial & Channel Attention + Fusion
        attn_feat_map, attn_maps = self.attention(feat_map)

        # Shared attention-enhanced representation
        pooled = self.global_pool(attn_feat_map).flatten(1)
        shared = self.shared_dropout(pooled)

        # Two prediction heads
        logits = self.classification_head(shared)
        probs = F.softmax(logits, dim=-1)
        severity = self.severity_head(shared).squeeze(-1)  # [B]

        return {
            "logits": logits,
            "probs": probs,
            "severity": severity,
            "shared_features": shared,
            "attn_feature_map": attn_feat_map,
            "attention_maps": attn_maps,
        }
