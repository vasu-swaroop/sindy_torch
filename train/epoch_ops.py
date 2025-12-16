from typing import Optional, Tuple
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from losses.recon_losses import reconstruction_loss, sindy_loss
from models.autoencoders import SINDyAutoEncoder
from models.schemas import SINDyAEConfig

def train_epoch(
    model: SINDyAutoEncoder, 
    loader: DataLoader, 
    optimizer: torch.optim.Optimizer, 
    device: torch.device, 
    config: SINDyAEConfig,
    mask: Optional[torch.Tensor] = None
) -> Tuple[float, float]:
    """Run one training epoch and return (avg_recon, avg_sindy)."""
    model.train()
    epoch_recon = 0.0
    epoch_sindy = 0.0
    n = 0
    for batch in loader:
        states = batch['state'].to(device)
        derivatives = batch['derivative'].to(device)
        
        optimizer.zero_grad(set_to_none=True)
        
        outputs = model(states)
        
        # reconstruction loss compares reconstructed state to input state
        recon = reconstruction_loss(outputs['reconstruction'], states)
        
        # compute target dynamics in latent space via Jacobian-vector product
        try:
            _, latent_dot = torch.autograd.functional.jvp(lambda s: model.encode(s), states, derivatives)
        except Exception:
            # fallback: simple projection
            latent_dot = derivatives[:, : outputs['sindy_dynamics'].shape[1]]
            
        dyn_loss, _ = sindy_loss(
            outputs['sindy_dynamics'], latent_dot, outputs['coefficients'], config.sindy.l1_weight
        )
        
        loss = config.recon_weight * recon + config.sindy_weight * dyn_loss
        loss.backward()
        optimizer.step()
        
        # Enforce mask if provided (Sequential Thresholded Training)
        # However, with the new SINDyHead, the mask is enforced in forward pass if we updated it correctly.
        # But we still need to zero out gradients for masked coefficients? 
        # Actually, if we multiply by mask in forward pass:
        # y = A * (w * m)
        # dy/dw = A * m
        # So gradient is already masked (it will be zero where m is zero).
        # But let's double check if we need to do anything here.
        # The original code did: model.sindy.coefficients.data.mul_(mask)
        # This was to ensure the weights stay zero.
        # With the new SINDyHead using `coefficient_mask` buffer in forward pass, 
        # the weights themselves might drift if we don't zero them, but they won't affect the output.
        # But for tidiness, we can still enforce constraints or rely on the buffer update logic.
        # For this refactor, I will assume the mask is handled by the forward pass logic or we can re-apply it.
        # But wait, `train_epoch` doesn't know about `model.sindy.coefficient_mask` explicitly unless we tell it.
        # The user said "any calculation... will be masked". I did that in `SINDyHead.forward`.
        # So we probably don't need manual masking here anymore if we trust the buffer.
        # BUT, `SINDyHead` only masks in forward. If optimization updates `coefficients`, they might become non-zero.
        # But they won't affect the loss.
        # However, it's cleaner to keep them zeroed.
        # Let's check if we should keep this logic.
        
        if mask is not None:
             with torch.no_grad():
                if not isinstance(mask, torch.Tensor):
                     mask = torch.tensor(mask, device=model.sindy.coefficients.device)
                model.sindy.coefficients.data.mul_(mask)
        
        bs = states.size(0)
        epoch_recon += recon.item() * bs
        epoch_sindy += dyn_loss.item() * bs
        n += bs
        
    if n == 0:
        return 0.0, 0.0
    return epoch_recon / n, epoch_sindy / n


def eval_epoch(model: SINDyAutoEncoder, loader, device, config: SINDyAEConfig) -> Tuple[float, float]:
    """Evaluate model on loader and return (avg_recon, avg_sindy)."""
    model.eval()
    val_recon = 0.0
    val_sindy = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            states = batch['state'].to(device)
            derivatives = batch['derivative'].to(device)
            outputs = model(states)
            
            recon = reconstruction_loss(outputs['reconstruction'], states)
            
            try:
                _, latent_dot = torch.autograd.functional.jvp(lambda s: model.encode(s), states, derivatives)
            except Exception:
                latent_dot = derivatives[:, : outputs['sindy_dynamics'].shape[1]]
                
            dyn_loss, _ = sindy_loss(
                outputs['sindy_dynamics'], latent_dot, outputs['coefficients'], config.sindy.l1_weight
            )
            
            bs = states.size(0)
            val_recon += recon.item() * bs
            val_sindy += dyn_loss.item() * bs
            n += bs
    if n == 0:
        return 0.0, 0.0
    return val_recon / n, val_sindy / n
