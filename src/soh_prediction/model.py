"""Compact Conv1D + GAP + Q/V-gated SOH regression model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    input_channels: int = 43
    conv_channels: tuple[int, int] = (64, 128)
    embedding_dim: int = 128
    dropout: float = 0.1

    def to_dict(self) -> dict:
        result = asdict(self)
        result["conv_channels"] = list(self.conv_channels)
        return result


class QVFeatureFusion(nn.Module):
    """Lightweight query/value feature gating used after global pooling.

    The supplied report describes Q/V projections but does not provide all
    implementation equations. This module uses a sigmoid query gate to weight
    a value projection; it is attention-inspired feature fusion, not a
    transformer or full query-key-value self-attention block.
    """

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.query_projection = nn.Linear(embedding_dim, embedding_dim)
        self.value_projection = nn.Linear(embedding_dim, embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)
        self.activation = nn.Sigmoid()

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        query_gate = self.activation(self.query_projection(pooled))
        value = self.value_projection(pooled)
        return self.output_projection(query_gate * value)


class CRateAwareSOHNet(nn.Module):
    """Predict normalized battery SOH from ``(batch, 43, 50)`` sequences."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        first_channels, second_channels = self.config.conv_channels
        if second_channels != self.config.embedding_dim:
            raise ValueError("the second Conv1D width must equal embedding_dim")

        self.encoder = nn.Sequential(
            nn.Conv1d(self.config.input_channels, first_channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(first_channels, second_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.feature_fusion = QVFeatureFusion(self.config.embedding_dim)
        self.regression_head = nn.Sequential(
            nn.Linear(self.config.embedding_dim, self.config.embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.config.embedding_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[1] != self.config.input_channels:
            raise ValueError(
                f"expected input (batch, {self.config.input_channels}, time), "
                f"received {tuple(inputs.shape)}"
            )
        encoded = self.encoder(inputs)
        pooled = self.global_pool(encoded).squeeze(-1)
        fused = self.feature_fusion(pooled)
        return self.regression_head(fused).squeeze(-1)
