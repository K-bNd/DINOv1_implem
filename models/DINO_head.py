"""Projection head module for DINOv1."""

import torch
import torch.nn.functional as F
from torch import nn

from configs.config_models import ConfigDINO_Head


class DINO_Head(nn.Module):
    """MLP projection head with L2 normalization and a weight-normalized output layer."""

    def __init__(self, in_dim: int, config: ConfigDINO_Head) -> None:
        """Initialize the DINO projection head.

        Args:
            in_dim (int): Input feature dimension produced by the backbone.
            config (ConfigDINO_Head): Projection head hyperparameter configuration.
        """
        super().__init__()

        self.in_dim = in_dim
        self.hidden_dim = config.hidden_dim
        self.bottleneck_dim = config.bottleneck_dim
        self.out_dim = config.out_dim

        layers = [
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.bottleneck_dim),
        ]

        if config.use_bn:
            layers.insert(1, nn.BatchNorm1d(self.hidden_dim))
            layers.insert(4, nn.BatchNorm1d(self.hidden_dim))

        self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)

        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(self.bottleneck_dim, self.out_dim)
        )

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project backbone features into the normalized DINO output space.

        Args:
            x (torch.Tensor): Input feature tensor of shape `(batch_size, in_dim)`.

        Returns:
            torch.Tensor: Projected logits of shape `(batch_size, out_dim)`.
        """
        x = self.mlp(x)
        x = F.normalize(x, dim=-1)
        x = self.last_layer(x)
        return x
