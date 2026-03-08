# SINDy Torch Project Skills

## Project-Specific Skills

### train
Train SINDyAE model with configuration.
```bash
python run_train.py --config configs/experiment.yaml
```
Key options: `--training.epochs`, `--sindy.poly_order`, `--model.latent_dim`

### compare
Compare sindy_torch implementation with CLERA reference.
Checks for differences in:
- Model architecture (SINDyAE, MLP, SINDy)
- Loss functions
- Training loop behavior
- Jacobian computation

### refactor
Refactor code to match CLERA patterns:
- Dataclass configs
- YAML-based experiments
- Clean module organization
- Proper type hints

### simplify
Review and simplify code:
- Check for duplicate code
- Improve reuse patterns
- Remove dead code

## Common Tasks

### Run Training Experiment
```bash
python run_train.py --config configs/ode_lorenz.yaml --training.epochs 500
```

### Test Model Forward Pass
```python
from models.autoencoder import SINDyAE, create_sindy_ae_config
import torch

config = create_sindy_ae_config(input_dim=100, latent_dim=6)
model = SINDyAE(config)
x = torch.randn(10, 100)
out = model(x)
```

### Load from Checkpoint
```python
from train.checkpoint_utils import load_checkpoint, load_for_transfer_learning
load_checkpoint(model, optimizer, 'path/to/model.pt')
load_for_transfer_learning(model, 'pretrained.pt', load_classifier=False)
```

### Compute Losses
```python
from losses.sindy_losses import apply_sindy_ae_loss, compute_refinement_loss
loss = apply_sindy_ae_loss(model, loss_weights, out_dict, inp_data)
refine_loss = compute_refinement_loss(model, loss_weights, out_dict, inp_data)
```

## Key Files

| File | Purpose |
|------|---------|
| `models/autoencoder.py` | SINDyAE, SINDy, MLP models |
| `models/schemas.py` | Config dataclasses |
| `losses/sindy_losses.py` | Loss functions |
| `train/training.py` | Training loop |
| `train/checkpoint_utils.py` | Save/load utilities |
| `configs/config_utils.py` | YAML config loading |
| `src/core/loss_tracker.py` | Loss tracking/plotting |

## CLERA Reference

Location: `../CLERA/`
Key reference files:
- `src/torch_impl/autoencoder.py` - Reference architecture
- `src/torch_impl/training.py` - Reference training loop
- `src/torch_impl/losses.py` - Reference loss functions