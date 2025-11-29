from __future__ import annotations

import itertools
from math import comb
from torch import nn
import torch

from .schemas import SINDyParams


class SINDyLibrary(nn.Module):
    """Construct polynomial/sinusoidal feature libraries for latent dynamics."""

    def __init__(self, latent_dim: int, params: SINDyParams) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.params = params
        self.feature_dim = self._compute_feature_dim()

    def _compute_feature_dim(self) -> int:
        dim = 0
        if self.params.include_constant:
            dim += 1
        for degree in range(1, self.params.poly_order + 1):
            dim += comb(self.latent_dim + degree - 1, degree)
        if self.params.include_sine:
            dim += self.latent_dim
        return dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        batch_size = z.shape[0]
        features: list[torch.Tensor] = []
        if self.params.include_constant:
            features.append(torch.ones(batch_size, 1, device=z.device, dtype=z.dtype))

        # Linear terms
        features.append(z)

        # Higher-order monomials (with combinations)
        for degree in range(2, self.params.poly_order + 1):
            for combo in itertools.combinations_with_replacement(range(self.latent_dim), degree):
                term = torch.ones(batch_size, 1, device=z.device, dtype=z.dtype)
                for idx in combo:
                    term = term * z[:, idx : idx + 1]
                features.append(term)

        if self.params.include_sine:
            features.append(torch.sin(z))

        library = torch.cat(features, dim=1)
        return library


class SINDyHead(nn.Module):
    """Linear dynamical model on top of a differentiable library."""

    def __init__(self, latent_dim: int, params: SINDyParams) -> None:
        super().__init__()
        self.params = params
        self.library_builder = SINDyLibrary(latent_dim=latent_dim, params=params)
        self.coefficients = nn.Parameter(
            torch.zeros(self.library_builder.feature_dim, latent_dim)
        )
        nn.init.xavier_normal_(self.coefficients)

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        library = self.library_builder(latent) * self.params.library_scaling
        dynamics = library @ self.coefficients
        return dynamics, library

    def sparsify(self) -> None:
        with torch.no_grad():
            mask = self.coefficients.abs() < self.params.threshold
            self.coefficients[mask] = 0.0

def print_sindy_equations(sindy_head: SINDyHead) -> None:
    """Print the learned SINDy equations in a human-readable format."""
    coeffs = sindy_head.coefficients.detach().cpu().numpy()
    feature_names = []
    if sindy_head.params.include_constant:
        feature_names.append("1")
    latent_dim = coeffs.shape[1]
    for degree in range(1, sindy_head.params.poly_order + 1):
        for combo in itertools.combinations_with_replacement(range(latent_dim), degree):
            name = "*".join([f"z{idx}" for idx in combo])
            feature_names.append(name)
    if sindy_head.params.include_sine:
        for i in range(latent_dim):
            feature_names.append(f"sin(z{i})")

    for i in range(latent_dim):
        equation_terms = []
        for j, feature_name in enumerate(feature_names):
            coef = coeffs[j, i]
            if abs(coef) > 1e-6:
                equation_terms.append(f"({coef:.4f})*{feature_name}")
        equation = " + ".join(equation_terms) if equation_terms else "0"
        print(f"dz{i}/dt = {equation}")
    