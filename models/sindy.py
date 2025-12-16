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
        self.register_buffer("coefficient_mask", torch.ones_like(self.coefficients))

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        library = self.library_builder(latent) * self.params.library_scaling
        masked_coeffs = self.coefficients * self.coefficient_mask
        dynamics = library @ masked_coeffs
        return dynamics, library

    def sparsify(self) -> None:
        with torch.no_grad():
            mask = self.coefficients.abs() < self.params.threshold
            self.coefficient_mask[mask] = 0.0
            self.coefficients.data.mul_(self.coefficient_mask)

    def stlsq(self, library: torch.Tensor, target: torch.Tensor, threshold: float | None = None, max_iter: int = 10) -> None:
        """Perform Sequential Thresholded Least Squares (STLSQ).

        Args:
            library: (N, p) feature/library matrix (already scaled as in forward)
            target: (N, m) target derivatives in latent space
            threshold: if provided, override self.params.threshold for sparsity
            max_iter: maximum STLSQ iterations

        The method updates self.coefficients in-place.
        """
        if threshold is None:
            threshold = float(self.params.threshold)

        device = self.coefficients.device
        dtype = self.coefficients.dtype

        L = library.to(device=device, dtype=dtype)
        Y = target.to(device=device, dtype=dtype)

        n_features = L.shape[1]
        n_targets = Y.shape[1]

        # Initial least squares solution via pseudo-inverse
        try:
            pinv = torch.linalg.pinv(L)
            coef = (pinv @ Y).clone()
        except Exception:
            # fallback: use normal equation with regularization
            LtL = L.T @ L
            reg = 1e-6 * torch.eye(LtL.shape[0], device=device, dtype=dtype)
            coef = torch.linalg.solve(LtL + reg, L.T @ Y)

        # Iterative thresholding
        for it in range(max_iter):
            small_mask = coef.abs() < threshold
            # Also respect the global mask if already set? 
            # Ideally STLSQ finds the sparsity pattern from scratch or respects existing constraints.
            # Here we usually run STLSQ from scratch or on top of current beliefs.
            # Let's enforce the hard mask if it was somehow manually set to 0, 
            # but usually STLSQ determines the mask.
            # However, if we want "global mask" behavior where once it's 0 it stays 0,
            # we should AND it with self.coefficient_mask.
            # But usually STLSQ re-evaluates. 
            # For now, let's let STLSQ determine the new mask, but update self.coefficient_mask at the end.
            
            new_coef = coef.clone()
            
            for j in range(n_targets):
                support = (~small_mask[:, j]).nonzero(as_tuple=False).squeeze(1)
                if support.numel() == 0:
                    # no active features, leave zeros
                    new_coef[:, j] = 0.0
                    continue
                # Solve least squares on supported features only
                Ls = L[:, support]
                Ys = Y[:, j:j+1]
                try:
                    pinv_s = torch.linalg.pinv(Ls)
                    sol = pinv_s @ Ys
                except Exception:
                    # fallback using normal equations with tiny regularization
                    LtLs = Ls.T @ Ls
                    reg = 1e-6 * torch.eye(LtLs.shape[0], device=device, dtype=dtype)
                    sol = torch.linalg.solve(LtLs + reg, Ls.T @ Ys)
                # place back into full vector
                tmp = torch.zeros((n_features, 1), device=device, dtype=dtype)
                tmp[support, 0:1] = sol
                new_coef[:, j:j+1] = tmp

            # apply thresholding
            new_small_mask = new_coef.abs() < threshold
            # If no change in supports, we converged
            if torch.equal(new_small_mask, small_mask):
                coef = new_coef
                break
            coef = new_coef

        # write back
        with torch.no_grad():
            self.coefficients.copy_(coef)
            # Update the buffer mask based on the result
            self.coefficient_mask.copy_((coef.abs() >= threshold).float())
            self.coefficients.mul_(self.coefficient_mask)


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
    