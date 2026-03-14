# /config-create - Interactive Config Generator

Create new experiment configurations through an interactive questionnaire. Generates valid YAML configs for NAS experiments.

## Usage

```bash
/config-create [options]
```

## Options

- `--ode <dataset>`: Pre-select ODE dataset (lorenz, sine_harmonic, pendulum, du_ffing, henon_attractor)
- `--output <path>`: Output YAML file path (default: configs/nas_experiment.yaml)
- `--non-interactive`: Use default values for all prompts
- `--template <name>`: Start from existing template (lorenz, classification)

## Interactive Flow

The generator walks through these questions:

### 1. ODE Dataset Selection

Which dynamics dataset to use?

```
Select ODE type:
[1] Lorenz system (chaotic 3D)
[2] Sine harmonic (periodic 1D)
[3] Pendulum oscillations (nonlinear 2D)
[4] Duffing oscillator (bistable)
[5] Henon attractor (discrete-time chaos)
[6] Custom ODE function path
```

Selected dataset determines:
- State dimension (number of variables)
- Trajectory generation parameters
- Default latent space expectations

### 2. NAS Search Configuration

What level of architecture exploration?

```
Search type:
[1] Basic - Latent dim & poly order only
[2] Full - Include network widths, activation options
[3] Emergent - Maximum architectural novelty
```

### 3. Hyperparameter Ranges

Custom search space bounds:

```
Latent dimension search range:
  Min: [4] (suggested)
  Max: [16] (suggested)
  Discrete values only? [n]o/(y)es

Polynomial order range:
  Min: [1]
  Max: [3]
```

### 4. Loss Weight Configuration

Balance between reconstruction and sparsity:

```
Reconstruction loss weight: [1.0]
SINDy dynamics (z-space) weight: [0.5]
SINDy dynamics (x-space) weight: [0.25]
Classification loss weight: [0.1] if using classification
L1 regularization strength: [0.00001]
```

### 5. Training Parameters

Compute resources and training schedule:

```
Training epochs: [500] (min: 100)
Batch size: [256]
Learning rate: [0.001]
Validation split: [0.0] (disable)
Number of classes: [N/A] for unsupervised
```

### 6. SINDy Library Options

Which nonlinear terms to include?

```
Polynomial order: [2] (max: 5)
Include sine terms? [(y)]es/no
Include exp terms? yes/(n)o
Include tanh terms? no/(y)es
Include reciprocal terms? no/(y)es
Include log terms? no/(y)es

Sequential thresholding enabled? [y]es/no
Coefficient threshold for sparsification: [0.001]
```

### 7. Output Validation

Config is validated against `models/schemas.py` dataclasses before output:
- All required fields present
- Type checks (int vs float, list vs scalar)
- Reasonable bounds checked
- YAML syntax valid

## Example Sessions

### Quick Lorenz search with defaults
```bash
/config-create --ode lorenz --non-interactive --output configs/lorenz_nas.yaml
```

### Interactive full configuration
```bash
/config-create
# Then answer prompts:
# ODE: 1 (Lorenz)
# Search type: 2 (Full)
# Latent dim: 4 to 16
# Poly order: 1 to 3
# ...etc...
```

### Classification experiment template
```bash
/config-create --template classification --ode pendulum
```

## Generated YAML Structure

Output follows this structure:

```yaml
name: nas_lorenz_search_20240310
algorithm: evolutionary
n_trials: 50

dataset:
  type: lorenz
  t_range: [0, 10]
  dt: 0.008
  n_samples: 2000

search_space:
  latent_dim: {min: 4, max: 16}
  poly_order: {min: 1, max: 3}
  include_sine: [true, false]
  ae_widths_0: {log_scale: true, min: 32, max: 512}

loss_weights:
  recon_wt: 1.0
  sindy_wt_z: 0.5
  sindy_wt_x: 0.25
  class_wt: 0.0
  l1_reg: 0.00001

training:
  epochs: 500
  batch_size: 256
  lr: 0.001

model_config:
  input_dim: 3
  latent_dim_target: 4
  ae_widths: [128, 64]
  activation: relu
  include_sine: true
  include_exp: false

nas_features:
  search_type: full
  mutation_enabled: true
  emergent_search: true
```

## Code Location

- Interactive generator: `.claude/commands/config_create_impl.py`
- YAML schema: `models/schemas.py` (InputParams, SINDyParams, TrainingParams)
- Validation: Uses dataclass validation before output
