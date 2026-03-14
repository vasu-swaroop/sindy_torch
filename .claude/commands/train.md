# Train SINDyAE Model

Run a SINDy autoencoder training experiment.

## Steps

1. Find or create a YAML config file for the experiment
2. Verify the config has all required fields:
   - model_config (input_dim, latent_dim, num_classes, ae_widths, etc.)
   - sindy_config (poly_order, include_sine, include_exp, etc.)
   - loss_weights (recon_wt, sindy_wt_z, sindy_wt_x, etc.)
   - train_settings (lr, num_epochs, batch_size, etc.)
   - training_config (experiment_name, save_model_path, etc.)
3. Run training with the config
4. Check loss curves and model checkpoint saved

## Arguments
- `$ARGUMENTS`: Path to YAML config file (optional, will look for existing configs if not provided)

## Example Usage
```
/train configs/experiment.yaml
```