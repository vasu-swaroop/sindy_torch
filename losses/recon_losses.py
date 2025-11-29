from __future__ import annotations

from typing import Tuple
import torch
from torch.nn import functional as F


def reconstruction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
	return F.mse_loss(pred, target)


def sindy_loss(
	predicted_derivative: torch.Tensor,
	target_derivative: torch.Tensor,
	coefficients: torch.Tensor,
	l1_weight: float,
) -> Tuple[torch.Tensor, dict]:
	mse = F.mse_loss(predicted_derivative, target_derivative)
	l1 = coefficients.abs().sum()
	total = mse + l1_weight * l1
	return total, {'mse': mse.detach(), 'l1': l1.detach()}


def commitment_loss(loss_value: torch.Tensor, weight: float) -> torch.Tensor:
	return weight * loss_value


def pinn_residual_loss(residual: torch.Tensor) -> torch.Tensor:
	return torch.mean(residual ** 2)
