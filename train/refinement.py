import torch
import torch.optim as optim
from tqdm import tqdm
from typing import Optional

from models.autoencoders import SINDyAutoEncoder
from models.schemas import SINDyAEConfig
from train.epoch_ops import train_epoch
from train import postprocess

def run_refinement(
    model: SINDyAutoEncoder,
    loader: torch.utils.data.DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    config: SINDyAEConfig,
    active_mask: Optional[torch.Tensor]
) -> None:
    """Run the refinement (fine-tuning) phase."""
    if config.training.refinement_epochs <= 0:
        return

    print(f"\nStarting Refinement Phase for {config.training.refinement_epochs} epochs...")
    
    # Ensure we have a mask if we haven't created one yet
    if active_mask is None:
         # Assuming we want to derive it from the current state if not provided
         active_mask = postprocess.apply_sequential_thresholding(
            model, 
            config.training.coefficient_threshold, 
            device=device,
            verbose=True
        )
        
    for epoch in tqdm(range(config.training.refinement_epochs)):
        train_recon, train_sindy = train_epoch(
            model, loader, optimizer, device, config, mask=active_mask
        )
        
        if (epoch + 1) % config.training.log_every == 0:
             print(f"Refine Epoch {epoch+1}: recon={train_recon:.5f}, sindy={train_sindy:.5f}")
