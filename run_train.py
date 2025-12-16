import sys
import yaml
import tyro
import torch
import numpy as np
from typing import Optional

from train.sindyae import train_sindy_autoencoder
from train import postprocess
from models.schemas import SINDyAEConfig
from models.sindy import print_sindy_equations


def load_config(path: str) -> dict:
    """Load configuration dictionary from a YAML file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def main() -> None:
    import argparse
    # 1. Handle optional YAML config loading as absolute base
    # We use argparse to robustly extract --config without manually slicing lists.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default=None)
    
    # helper args so we don't error on unknown flags that tyro will handle
    known_args, tyro_args = parser.parse_known_args()
    
    default_config = None
    if known_args.config:
        print(f"Loading base config from {known_args.config}")
        raw_dict = load_config(known_args.config)
        default_config = SINDyAEConfig.from_dict(raw_dict)
            
    # 2. Parse arguments using Tyro
    # If default_config is provided, tyro uses it as the base.
    # We pass 'tyro_args' which contains everything EXCEPT --config and its value
    config = tyro.cli(SINDyAEConfig, default=default_config, args=tyro_args)
    
    # 3. Train
    print(f"Starting training with config: {config.training}")
    
    model, dataset = train_sindy_autoencoder(config)

    # 4. Standard Post-processing
    thresh = config.sindy.threshold
    print(f"\n--- Post-processing (threshold={thresh}) ---")
    mask = postprocess.apply_sequential_thresholding(model, thresh, verbose=True)
    print(f"Active coefficients after thresholding: {mask.sum()}")

    print("Running post-threshold SINDy fit (numpy)...")
    _ = postprocess.post_threshold_sindy_fit(
        model,
        {'x': dataset.state.cpu().numpy(), 'dx': dataset.derivative.cpu().numpy()},
        poly_order=config.sindy.poly_order,
        include_sine=config.sindy.include_sine,
        threshold=thresh,
        batch_size=config.training.val_batch_size or 256,
        verbose=True,
    )
    print("Final learned SINDy equations:")
    print_sindy_equations(model.sindy)


if __name__ == "__main__":
    main()
