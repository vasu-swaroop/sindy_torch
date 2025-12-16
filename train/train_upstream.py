from __future__ import annotations

import pickle
from dataclasses import asdict
import numpy as np
import torch
from torch import nn

from models.autoencoders import SINDyAutoEncoder
from models.schemas import InputParams, SINDyParams, TrainingParams, LayerType
from losses.recon_losses import reconstruction_loss, sindy_loss
from models import sindy_utils
from train import postprocess


def create_torch_batch(data: dict, idxs: np.ndarray, device: torch.device):
    x = torch.from_numpy(data['x'][idxs]).float().to(device)
    dx = torch.from_numpy(data['dx'][idxs]).float().to(device)
    batch = {'x': x, 'dx': dx}
    if 'ddx' in data:
        batch['ddx'] = torch.from_numpy(data['ddx'][idxs]).float().to(device)
    return batch


def train_network(training_data: dict, val_data: dict, params: dict):
    """PyTorch port of the TF training loop from SindyAutoencoders.

    Expects params to contain keys roughly matching the TF version used in upstream;
    required keys used here: model_order, max_epochs, epoch_size, batch_size,
    print_progress (bool), print_frequency, sequential_thresholding (bool),
    threshold_frequency, coefficient_threshold, refinement_epochs, learning_rate,
    save_name, data_path, sindy_l1 (l1 regularization weight), sindy_weight.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Build model from params.model (if provided) or use defaults
    model_cfg = params.get('model_cfg')
    if model_cfg is None:
        # assume input dim matches training data
        input_dim = training_data['x'].shape[1]
        latent_dim = params.get('latent_dim', 3)
        input_params = InputParams(input_dim=input_dim, latent_dim=latent_dim)
    else:
        input_params = model_cfg

    sindy_params = SINDyParams(latent_dim=input_params.latent_dim, poly_order=params.get('poly_order', 3), include_sine=params.get('include_sine', False), l1_weight=params.get('sindy_l1', 1e-5))

    model = SINDyAutoEncoder(input_params, sindy_params).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params.get('learning_rate', 1e-3)))

    # bookkeeping
    validation_losses = []
    sindy_model_terms = [int(model.sindy.coefficients.abs().gt(0).sum().item())]

    batch_size = int(params['batch_size'])
    epoch_size = int(params.get('epoch_size', training_data['x'].shape[0]))
    max_epochs = int(params['max_epochs'])

    # utility to compute losses & metrics for a batch
    def batch_loss(model, batch):
        states = batch['x']
        derivatives = batch['dx']
        outputs = model(states)
        recon = reconstruction_loss(outputs['reconstruction'], states)
        # latent derivative via jvp
        try:
            _, latent_dot = torch.autograd.functional.jvp(lambda s: model.encode(s), states, derivatives)
        except Exception:
            # fallback: project derivatives
            latent_dot = derivatives[:, : outputs['sindy_dynamics'].shape[1]]
        dyn_loss, aux = sindy_loss(outputs['sindy_dynamics'], latent_dot, outputs['coefficients'], float(sindy_params.l1_weight))
        # total loss: decoder + sindy_weight * dyn_loss
        total = recon + float(params.get('sindy_weight', 1.0)) * dyn_loss
        return total, {'decoder': recon.detach().cpu().item(), 'sindy': dyn_loss.detach().cpu().item()}

    print('TRAINING')
    for epoch in range(max_epochs):
        model.train()
        # iterate over epoch_size in batches
        for j in range(epoch_size // batch_size):
            batch_idxs = np.arange(j * batch_size, (j + 1) * batch_size)
            batch = create_torch_batch(training_data, batch_idxs, device)
            loss, _ = batch_loss(model, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # enforce coefficient mask if sequential thresholding applied previously
            if params.get('sequential_thresholding', False) and 'coefficient_mask' in params:
                with torch.no_grad():
                    mask = torch.from_numpy(params['coefficient_mask']).to(device)
                    model.sindy.coefficients.data *= mask

        if params.get('print_progress', True) and (epoch % params.get('print_frequency', 1) == 0):
            # compute validation loss on val_data
            model.eval()
            val_batch = create_torch_batch(val_data, np.arange(val_data['x'].shape[0]), device)
            with torch.no_grad():
                vloss, vmetrics = batch_loss(model, val_batch)
            validation_losses.append((epoch, vloss.item(), vmetrics))
            print(f"Epoch {epoch}: val_loss={vloss.item():.6f}, metrics={vmetrics}")

        # sequential thresholding
        if params.get('sequential_thresholding', False) and (epoch % params.get('threshold_frequency', 1) == 0) and (epoch > 0):
            with torch.no_grad():
                coeffs = model.sindy.coefficients.detach().cpu().numpy()
                # compute mask and store in params
                threshold_val = float(params.get('coefficient_threshold', 1e-3))
                # Use postprocess helper to apply mask so it prints when requested
                verbose_post = bool(params.get('post_threshold_verbose', False))
                mask = postprocess.apply_sequential_thresholding(model, threshold_val, device=device, verbose=verbose_post)
                params['coefficient_mask'] = mask
                print(f"THRESHOLDING: {int(mask.sum())} active coefficients")
                sindy_model_terms.append(int(mask.sum()))

                # Optional: perform numpy iterative SINDy fit (sindy_fit) on latent space
                if params.get('post_threshold_sindy_fit', False):
                    print('Running post-threshold numpy sindy_fit on latent variables...')
                    postprocess.post_threshold_sindy_fit(
                        model,
                        training_data,
                        poly_order=params.get('poly_order', 3),
                        include_sine=params.get('include_sine', False),
                        threshold=threshold_val,
                        batch_size=int(params.get('batch_size', 512)),
                        device=device,
                        verbose=verbose_post,
                    )

    # refinement phase
    print('REFINEMENT')
    refinement_epochs = int(params.get('refinement_epochs', 0))
    if refinement_epochs > 0:
        # optionally use a different optimizer or loss (here we reuse same)
        for i_ref in range(refinement_epochs):
            for j in range(epoch_size // batch_size):
                batch_idxs = np.arange(j * batch_size, (j + 1) * batch_size)
                batch = create_torch_batch(training_data, batch_idxs, device)
                loss, _ = batch_loss(model, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if params.get('sequential_thresholding', False) and 'coefficient_mask' in params:
                    with torch.no_grad():
                        mask = torch.from_numpy(params['coefficient_mask']).to(device)
                        model.sindy.coefficients.data *= mask
            if params.get('print_progress', True) and (i_ref % params.get('print_frequency', 1) == 0):
                model.eval()
                val_batch = create_torch_batch(val_data, np.arange(val_data['x'].shape[0]), device)
                with torch.no_grad():
                    vloss, vmetrics = batch_loss(model, val_batch)
                validation_losses.append((f'ref_{i_ref}', vloss.item(), vmetrics))
                print(f"Refine {i_ref}: val_loss={vloss.item():.6f}, metrics={vmetrics}")

    # save model and params
    save_path = params.get('data_path', '') + params.get('save_name', 'model.pth')
    torch.save(model.state_dict(), save_path)
    pickle.dump(params, open(save_path + '_params.pkl', 'wb'))

    # final eval
    model.eval()
    val_batch = create_torch_batch(val_data, np.arange(val_data['x'].shape[0]), device)
    with torch.no_grad():
        final_decoder, final_metrics = batch_loss(model, val_batch)
        coeffs = model.sindy.coefficients.detach().cpu().numpy()

    results = {
        'num_epochs': max_epochs,
        'sindy_coefficients': coeffs,
        'loss_decoder': final_decoder.item(),
        'validation_losses': validation_losses,
        'sindy_model_terms': np.array(sindy_model_terms),
    }

    return results
