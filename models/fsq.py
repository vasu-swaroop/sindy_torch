from __future__ import annotations

import torch
from torch import nn


class FSQQuantizer(nn.Module):
    """Finite Scalar Quantizer with straight-through gradients."""

    def __init__(self, levels: int = 8, beta: float = 0.25) -> None:
        super().__init__()
        if levels < 2:
            raise ValueError("levels must be >= 2 for FSQ")
        self.levels = levels
        self.beta = beta
        self.register_buffer('level_values', torch.linspace(-1.0, 1.0, levels))

    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        z_clamped = torch.clamp(z, -1.0, 1.0)
        # Map to index space and snap to nearest discrete level
        step = self.levels - 1
        scaled = (z_clamped + 1.0) * 0.5 * step
        indices = torch.round(scaled).long().clamp(0, step)
        quantized = self.level_values[indices]
        return quantized

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        quantized = self.quantize(z)
        # Straight-through estimator
        quantized_st = z + (quantized - z).detach()
        commitment_loss = self.beta * torch.mean((z.detach() - quantized) ** 2)
        return quantized_st, commitment_loss
