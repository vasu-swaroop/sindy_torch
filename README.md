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

Then run any training script, e.g.:

```bash
python -m train.ae
python -m train.sindyae
python -m train.sindyfsq
python -m train.sindypinn
```

Each script logs losses every few epochs and automatically leverages GPU when available.

## Extending

- Adjust `InputParams`, `SINDyParams`, `FSQParams`, or `TrainingParams` to explore new architectures.
- Swap in different datasets by matching the dictionary format returned by `PendulumDataset`.
- Use `models.sindy.SINDyHead.sparsify()` after training to prune tiny coefficients before exporting symbolic equations.
