# PINN + SINDy + FSQ Playground

This workspace provides a lightweight experimentation framework inspired by [SindyAutoencoders](https://github.com/kpchamp/SindyAutoencoders/). It focuses on discovering governing equations from raw trajectories via:

- **Autoencoders** that compress observations into smooth latent coordinates.
- **SINDy heads** that learn sparse latent dynamics.
- **Finite Scalar Quantization (FSQ)** to discretize latents for robust symbolic discovery.
- **Physics-Informed Neural Networks (PINNs)** that enforce known residuals directly in function space.

## Repository Map

```
data/
  load_data.py        # Pendulum dataset with states, derivatives, and timestamps
  examples/pendulum.py# Simulator producing rich metadata per trajectory
models/
  autoencoders.py     # AutoEncoder, SINDyAutoEncoder, FSQAutoEncoder
  sindy.py            # Library builder + linear dynamics head
  fsq.py              # Straight-through FSQ quantizer
losses/
  recon_losses.py     # Reconstruction, SINDy, FSQ, and PINN loss utilities
train/
  ae.py               # Pure reconstruction baseline
  sindyae.py          # AE + SINDy sparse dynamics
  sindyfsq.py         # AE + FSQ latent discretization
  sindypinn.py        # Pendulum PINN enforcing θ¨ + sinθ = 0
```

## Quickstart

Install dependencies:

```bash
pip install -r requirements.txt
```

Currently SINDy AE approaches suffer from hyperpaprams sensitivity. The goal of this repo is to build a framework for using Autoencoder Variants and SINDy to discover governing equations from raw trajectories which are less prone to hyperparameter sensitivity. To do this I want to explore this from the ground up using different backbones, quantizers, datasets, SINDy variants, and more. The plans is:-

1. Start with simple ODE's and build better hyperparams exploration schemes
2. Ablate over newer architectures like FSQ and compare with traditional autoencoder
3. Explore the limitations of different datatset types and how they relate to different backbones
4. Use real world biology, financial, and video datasets to validate the framework. Enhance and corroborate the paper:- https://www.biorxiv.org/content/10.1101/2024.09.19.613953v1 with the 