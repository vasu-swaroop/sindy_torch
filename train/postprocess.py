from __future__ import annotations
import numpy as np
import torch
from typing import Optional

from models import sindy_utils


def apply_sequential_thresholding(model, threshold: float, device: Optional[torch.device] = None, verbose: bool = False):
    """Apply threshold mask to model.sindy.coefficients in-place and return mask (numpy).

    mask elements are True where coefficient retained (abs > threshold).
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with torch.no_grad():
        coeffs = model.sindy.coefficients.detach().cpu().numpy()
        pre_active = np.count_nonzero(np.abs(coeffs) > 0.0)
        mask = np.abs(coeffs) > float(threshold)
        post_active = int(mask.sum())
        # apply mask to model (keep on same device/dtype)
        m = torch.from_numpy(mask).to(device=device, dtype=model.sindy.coefficients.dtype)
        model.sindy.coefficients.data *= m
    if verbose:
        total = coeffs.size
        print(f"apply_sequential_thresholding: threshold={threshold}, before_active_abs>0={pre_active}, after_active={post_active} of {total} total coefficients")
    return mask


def post_threshold_sindy_fit(model, dataset, poly_order: int = 3, include_sine: bool = False, threshold: float = 1e-3, batch_size: int = 512, device: Optional[torch.device] = None, verbose: bool = False):
    """Compute latent variables and latent derivatives from dataset, build library and run numpy `sindy_fit`.

    Writes resulting coefficients back into model.sindy.coefficients.
    dataset is expected to have `state` and `derivative` attributes (torch tensors or numpy arrays).
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # pull raw arrays: accept either a Dataset-like object (with .state/.derivative)
    # or a dict with keys 'x' and 'dx' (numpy arrays)
    if hasattr(dataset, 'state') and hasattr(dataset, 'derivative'):
        X_all = dataset.state
        dX_all = dataset.derivative
    elif isinstance(dataset, dict) and 'x' in dataset and 'dx' in dataset:
        X_all = dataset['x']
        dX_all = dataset['dx']
    else:
        raise ValueError("dataset must have .state/.derivative or be dict with 'x' and 'dx' keys")

    # convert to numpy if tensors
    if isinstance(X_all, torch.Tensor):
        X_np = X_all.cpu().numpy()
    else:
        X_np = np.asarray(X_all)
    if isinstance(dX_all, torch.Tensor):
        dX_np = dX_all.cpu().numpy()
    else:
        dX_np = np.asarray(dX_all)

    N = X_np.shape[0]
    if verbose:
        print(f"post_threshold_sindy_fit: N={N}, batch_size={batch_size}, poly_order={poly_order}, include_sine={include_sine}, threshold={threshold}")
    latent_list = []
    latent_dot_list = []

    # compute in batches using model.encode and jvp
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        xb = torch.from_numpy(X_np[start:end]).float().to(device)
        db = torch.from_numpy(dX_np[start:end]).float().to(device)
        if verbose:
            print(f" Encoding batch {start}:{end} / {N}")
        zb = model.encode(xb)
        try:
            _, jvp_z = torch.autograd.functional.jvp(lambda s: model.encode(s), xb, db)
        except Exception:
            # fallback: project input derivative
            jvp_z = db[:, : zb.shape[1]]
        latent_list.append(zb.detach().cpu().numpy())
        latent_dot_list.append(jvp_z.detach().cpu().numpy())

    Z = np.concatenate(latent_list, axis=0)
    Zdot = np.concatenate(latent_dot_list, axis=0)
    if verbose:
        print(f" Built latent arrays Z.shape={Z.shape}, Zdot.shape={Zdot.shape}")

    # build library and fit using numpy implementation
    Phi = sindy_utils.sindy_library(Z, poly_order=poly_order, include_sine=include_sine)
    if verbose:
        print(f" Built library Phi.shape={Phi.shape}")
    Xi = sindy_utils.sindy_fit(Phi, Zdot, coefficient_threshold=threshold)
    if verbose:
        print(f" Completed sindy_fit: Xi.shape={Xi.shape}, nonzero={int(np.count_nonzero(Xi))}")

    # write back into model
    with torch.no_grad():
        model.sindy.coefficients.copy_(torch.from_numpy(Xi).to(device=model.sindy.coefficients.device))
    if verbose:
        print("post_threshold_sindy_fit: coefficients written back to model.sindy.coefficients")
    return Xi
