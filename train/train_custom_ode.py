from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from train.sindyae import SINDyAEConfig, train_sindy_autoencoder
from train import postprocess
from models.schemas import InputParams, SINDyParams, TrainingParams, LayerType, ODEDataConfig
from models.sindy import print_sindy_equations


def simple_harmonic(z, t):
    """Simple harmonic oscillator: z = [x, v], dz/dt = [v, -omega^2 x]."""
    omega = 1.0
    x, v = z
    return [v, -omega * omega * x]


def main():
    # Create an ODE data config using a Python callable
    ode_cfg = ODEDataConfig(
        ode_func=simple_harmonic,
        n_ics=64,
        t0=0.0,
        t1=10.0,
        dt=0.005,
        state_dim=2,
        # raise to a higher dimension (embed into 4D) with stable decay on extras
        raise_to_dim=4,
        raise_type="stable",
        stable_alpha=0.5,
        ic_range=[(-1.0, 1.0), (-1.0, 1.0)],
    )

    config = SINDyAEConfig(
        data=ode_cfg,
        model=InputParams(
            input_dim=4,  # must match raised-to dimension
            latent_dim=3,
            hidden_dims=[128, 32],
            activation=LayerType.RELU,
            dropout=0.1,
            use_batch_norm=True,
        ),
        sindy=SINDyParams(latent_dim=3, poly_order=3, include_sine=True, threshold=1e-1, l1_weight=1e-5),
        training=TrainingParams(epochs=200, batch_size=512, learning_rate=1e-3, log_every=20, val_split=0.2, val_batch_size=256),
        recon_weight=1.0,
        sindy_weight=10.0,
        seed=42,
    )

    # Run training (this will print progress and learned equations periodically)
    model, dataset = train_sindy_autoencoder(config)

    # Post-processing: apply sequential thresholding and optional numpy SINDy fit
    thresh = config.sindy.threshold
    print(f"Applying sequential thresholding with threshold={thresh}")
    mask = postprocess.apply_sequential_thresholding(model, thresh, verbose=True)
    print(f"Active coefficients after thresholding: {mask.sum()}")

    # Run numpy-side sindy_fit to refine coefficients (matches upstream behavior)
    print("Running post-threshold SINDy fit (numpy)...")
    Xi = postprocess.post_threshold_sindy_fit(
        model,
        {'x': dataset.state.cpu().numpy(), 'dx': dataset.derivative.cpu().numpy()},
        poly_order=config.sindy.poly_order,
        include_sine=config.sindy.include_sine,
        threshold=thresh,
        batch_size=256,
        verbose=True,
    )
    print("Post-threshold fit applied.")
    # Print final learned SINDy equations (human-readable)
    print("Final learned SINDy equations:")
    print_sindy_equations(model.sindy)


if __name__ == "__main__":
    main()
