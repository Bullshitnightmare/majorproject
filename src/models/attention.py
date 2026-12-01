"""Module 4: Spatial and Channel Attention with configurable feature fusion."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Emphasizes the most informative feature channels via AvgPool + MaxPool shared MLP."""

    def __init__(self, in_channels: int, reduction_ratio: int = 16) -> None:
        super().__init__()
        mid_channels = max(in_channels // reduction_ratio, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        attn = self.sigmoid(avg_out + max_out)
        return x * attn, attn


class SpatialAttention(nn.Module):
    """Focuses on salient spatial lung regions using channel-wise pooling + 7x7 conv."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size not in (3, 5, 7):
            raise ValueError(f"kernel_size must be 3, 5, or 7; got {kernel_size}")
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        pooled = torch.cat([avg_map, max_map], dim=1)
        attn = self.sigmoid(self.conv(pooled))
        return x * attn, attn


class DualAttentionModule(nn.Module):
    """
    Dual-head Spatial + Channel Attention with feature fusion.

    Supports ablation modes:
      - 'dual': both Channel Attention and Spatial Attention + fusion
      - 'channel': Channel Attention only
      - 'spatial': Spatial Attention only
      - 'none': identity pass-through (Vanilla DenseNet121 baseline)
    """

    def __init__(
        self,
        in_channels: int = 1024,
        attention_type: str = "dual",
        fusion_mode: str = "parallel_residual",
        reduction_ratio: int = 16,
        spatial_kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.attention_type = attention_type.lower()
        self.fusion_mode = fusion_mode.lower()

        if self.attention_type not in ("dual", "channel", "spatial", "none"):
            raise ValueError(f"Invalid attention_type: {attention_type}")
        if self.fusion_mode not in ("parallel_residual", "sequential", "gated"):
            raise ValueError(f"Invalid fusion_mode: {fusion_mode}")

        self.channel_attn: Optional[ChannelAttention] = (
            ChannelAttention(in_channels, reduction_ratio)
            if self.attention_type in ("dual", "channel")
            else None
        )
        self.spatial_attn: Optional[SpatialAttention] = (
            SpatialAttention(spatial_kernel_size)
            if self.attention_type in ("dual", "spatial")
            else None
        )

        if self.attention_type == "dual" and self.fusion_mode == "parallel_residual":
            self.fusion_proj = nn.Sequential(
                nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=False),
            )
        elif self.attention_type == "dual" and self.fusion_mode == "gated":
            self.gate_conv = nn.Sequential(
                nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        ch_map: Optional[torch.Tensor] = None
        sp_map: Optional[torch.Tensor] = None

        if self.attention_type == "none":
            return x, {"channel_map": None, "spatial_map": None}

        if self.attention_type == "channel":
            assert self.channel_attn is not None
            f_ch, ch_map = self.channel_attn(x)
            return x + f_ch, {"channel_map": ch_map, "spatial_map": None}

        if self.attention_type == "spatial":
            assert self.spatial_attn is not None
            f_sp, sp_map = self.spatial_attn(x)
            return x + f_sp, {"channel_map": None, "spatial_map": sp_map}

        # Dual attention
        assert self.channel_attn is not None and self.spatial_attn is not None
        if self.fusion_mode == "sequential":
            f_ch, ch_map = self.channel_attn(x)
            f_sp, sp_map = self.spatial_attn(f_ch)
            out = x + f_sp
        elif self.fusion_mode == "gated":
            f_ch, ch_map = self.channel_attn(x)
            f_sp, sp_map = self.spatial_attn(x)
            gate = self.gate_conv(torch.cat([f_ch, f_sp], dim=1))
            out = x + gate * f_ch + (1.0 - gate) * f_sp
        else:
            # parallel_residual fusion
            f_ch, ch_map = self.channel_attn(x)
            f_sp, sp_map = self.spatial_attn(x)
            fused = self.fusion_proj(torch.cat([f_ch, f_sp], dim=1))
            out = x + fused

        return out, {"channel_map": ch_map, "spatial_map": sp_map}
