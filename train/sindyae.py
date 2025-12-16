from __future__ import annotations
from tqdm import tqdm
from typing import Optional

import torch
from torch.utils.data import DataLoader

from data.load_data import build_dataset
from data.data_utils import make_train_val_loaders
from models.autoencoders import SINDyAutoEncoder
from models.schemas import SINDyAEConfig
from models.sindy import print_sindy_equations
from train import postprocess
from train.model_utils import create_model_and_dataset, create_optimizer
from train.epoch_ops import train_epoch, eval_epoch
from train.refinement import run_refinement

def train_sindy_autoencoder(config: SINDyAEConfig) -> tuple[SINDyAutoEncoder, torch.utils.data.Dataset]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Dataset & Loaders
    # We can use create_model_and_dataset to get model and dataset
    model, dataset = create_model_and_dataset(config)
    
    train_loader, val_loader = make_train_val_loaders(dataset, config.training, seed=config.seed)
    
    # 2. Optimizer
    optimizer = create_optimizer(model, config)

    # Mask for sequential thresholding
    active_mask: Optional[torch.Tensor] = None

    # 3. Main Training Loop
    print(f"Starting training for {config.training.epochs} epochs...")
    for epoch in tqdm(range(config.training.epochs)):
        # Train one epoch (enforcing mask if active)
        train_recon, train_sindy = train_epoch(
            model, train_loader, optimizer, device, config, mask=active_mask
        )

        # Periodic Thresholding
        if config.training.sequential_thresholding and (epoch > 0) and \
           ((epoch + 1) % config.training.threshold_frequency == 0):
            print(f"--- Running Periodic Thresholding (Epoch {epoch+1}) ---")
            active_mask = postprocess.apply_sequential_thresholding(
                model, 
                config.training.coefficient_threshold, 
                device=device,
                verbose=True
            )
        
        # Periodic Logging
        if (epoch + 1) % config.training.log_every == 0:
            print(f"Epoch {epoch+1}: recon={train_recon:.5f}, sindy={train_sindy:.5f}")
            print_sindy_equations(model.sindy)
            if val_loader is not None:
                val_recon, val_sindy = eval_epoch(model, val_loader, device, config)
                print(f"  Val: recon={val_recon:.5f}, sindy={val_sindy:.5f}")

    # 4. Refinement Phase
    run_refinement(model, train_loader, optimizer, device, config, active_mask)

    # Final sparsification just to be safe (syncs model state)
    model.sindy.sparsify()
    
    return model, dataset
