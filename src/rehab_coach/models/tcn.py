"""Strictly causal dilated Temporal Convolutional Network (TCN) for sequence classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalConvBlock(nn.Module):
    """Residual 1D dilated causal convolution block (left-only padding)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.gelu(self.bn1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(F.gelu(self.bn2(self.conv2(h))))
        return x + h


class TemporalConvNet(nn.Module):
    """Causal TCN mapping ``(B, T, D)`` pose/physics windows to ``(B, C)`` logits."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 4,
        hidden_dim: int = 64,
        num_blocks: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Conv1d(in_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.Sequential(
            *[
                _CausalConvBlock(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    dropout=dropout,
                )
                for i in range(num_blocks)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return strictly causal temporal feature map ``(B, hidden_dim, T)``."""
        h = self.input_proj(x.transpose(1, 2))
        return self.blocks(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        pooled = torch.cat([h[:, :, -1], h.mean(dim=-1)], dim=-1)
        return self.head(pooled)
