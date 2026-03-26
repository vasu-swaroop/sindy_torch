# NAS System - Complete Integration Guide

## Overview

The Neural Architecture Search (NAS) system is now fully connected to actual SINDy training. This document explains the complete architecture and how everything works together.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    User Commands / CLI Skills                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Agent Orchestration                          │
│                 nas/agent.py (NASAgent)                         │
│  - Manages search lifecycle                                      │
│  - Coordinates trials                                            │
│  - Tracks progress                                               │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────────┐
│Search         │    │Experiment     │    │Git Workflow        │
│Algorithm      │◄──│Tracker        │◄───│(nas/git_utils.py)  │
│(nas/search_  │    │(SQLite DB)    │    │- Branch creation   │
│ algorithms.py│    │                │    │- Commit tracking   │
└───────────────┘    └───────────────┘    └───────────────────┘
        ▲                     ▲
        │                     │
        ▼                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Training Execution                               │
│           nas/training_integration.py                            │
│  - NASTrainingExecutor                                           │
│  - Loads ODE datasets                                            │
│  - Runs actual SINDy training                                    │
│  - Extracts metrics (recon loss, sparsity)                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              Original SINDy Training Pipeline                    │
│                train/training.py                                 │
│  - train_network()                                              │
│  - apply_sindy_ae_loss                                          │
│  - apply_coefficient_thresholding                               │
│  - Loss tracking                                                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    NAS Analysis & Steering                       │
│  Comparison: Pareto front, statistics                           │
│  Paper Referral: Orthogonal exploration via MCP                 │
│  Dashboard: Progress tracking, agent comments                   │
└─────────────────────────────────────────────────────────────────┘
```

## Key Integration Points

### 1. NAS Agent → Actual Training (`agent.py`)

The `NASAgent.run()` method now supports real training execution:

```python
# Example usage:
config = AgentConfig(
    search_algorithm='random',
    n_trials=50,
    dry_run=False  # Enable actual training
)

agent = NASAgent(search_space, config)
for result in agent.run(max_trials=10, use_actual_training=True):
    print(f"Trial {result.trial_id}: loss={result.metrics['reconstruction_loss']}")
```

**Flow:**
1. Agent suggests configuration via search algorithm
2. `NASTrainingExecutor.run_trial()` is called with the config
3. Training data (pendulum/duffing) is loaded once and cached
4. Actual SINDy training runs via `train_network()`
5. Metrics extracted: reconstruction loss, sparsity, active coefficients
6. Results recorded back to agent for next suggestion

### 2. Experiment Tracking

Every trial creates a database record:

```python
experiment_record = self.tracker.create_experiment(
    name=f"trial_{trial_id}_{config_hash}",
    base_config=base_config,
    architecture_config=config,
    status="pending"
)
```

Git info (branch, commit hash) is automatically associated for reproducibility.

### 3. Data Caching

To speed up multi-trial sessions, training data is loaded once:

```python
if use_actual_training and self.training_executor:
    train_data, val_data = load_ode_data(self.config.dataset_name)
    self._train_data = train_data
    self._val_data = val_data
```

Available datasets:
- `pendulum` - Simple harmonic oscillator
- `duffing` - Nonlinear Duffing oscillator
- `lotka_volterra` - Predator-prey dynamics

## File Structure

```
sindy_torch/
├── nas/
│   ├── __init__.py                    # Module exports
│   ├── experiment_tracker.py          # SQLite tracking system
│   ├── search_algorithms.py           # Grid, Random, Bayesian, Evolutionary
│   ├── agent.py                       # Agent orchestration (UPDATED)
│   ├── git_utils.py                   # Git workflow automation
│   ├── comparison.py                  # Pareto analysis
│   ├── paper_referral.py              # MCP integration
│   ├── dashboard.py                   # Interactive progress
│   └── training_integration.py        # Training execution (NEW)
├── train/
│   ├── training.py                    # Original SINDy trainer
│   └── ...
└── examples/
    └── nas_example.py                 # Usage example (NEW)
```

## Complete Workflow Example

### Step 1: Define Search Space

```python
from nas.search_algorithms import SearchSpaceFactory

search_space = SearchSpaceFactory.create_sindy_basic()
# Hyperparameters: latent_dim, poly_order, include_sine, include_exp
```

### Step 2: Configure Agent

```python
from nas.agent import AgentConfig

config = AgentConfig(
    search_algorithm='bayesian',  # or 'grid', 'random', 'evolutionary'
    n_trials=100,
    objective_metric='reconstruction_loss',
    dataset_name='pendulum',
    dry_run=False  # Enable actual training
)
```

### Step 3: Run Search

```python
from nas.agent import NASAgent

agent = NASAgent(search_space, config, script_dir='.')

for result in agent.run(max_trials=10, use_actual_training=True):
    print(f"Trial {result.trial_id}:")
    print(f"  Config: latent_dim={result.config['latent_dim']}")
    print(f"  Recon Loss: {result.metrics['reconstruction_loss']:.6f}")
```

### Step 4: Analyze Results

```python
from nas.comparison import ArchitectureComparator, MetricsDashboard

comparator = ArchitectureComparator(agent.tracker)
dashboard = MetricsDashboard(comparator)

# Get Pareto front (sparsity vs accuracy tradeoff)
pareto = comparator.compare_sparsity_vs_accuracy()
print(f"Pareto-optimal: {len(pareto['pareto_front'])}")

# Generate summary report
report = dashboard.generate_summary_report()
print(report)
```

## CLI Skills

Available commands for NAS operations:

| Command | Description |
|---------|-----------|
| `nas-start-search` | Quick search with specified algorithm |
| `nas-run-exp` | Full experiment with auto-tracking |
| `nas-full-session` | Complete workflow + analysis |
| `nas-compare-par` | Pareto front analysis |
| `nas-analyze` | Detailed results analysis |
| `nas-progress` | Live progress tracking |
| `nas-orthogonal` | Explore orthogonal research directions |
| `nas-comment` | Guide agents via comments |
| `nas-branches` | Git branch management |

## Integration with Training System

### Modified Files

**`nas/agent.py`**: Added actual training execution support
```python
self.training_executor = NASTrainingExecutor(script_dir)
self._train_data, self._val_data = load_ode_data(dataset_name)

# In run():
if use_actual_training and self.training_executor:
    metrics = self._run_trial_with_training(trial_id, config)
```

**`nas/training_integration.py`** (NEW): Bridges NAS to training
```python
class NASTrainingExecutor:
    def run_trial(self, config_dict, train_data, val_data, ...):
        # Dynamically create SINDyAE config from NAS suggestion
        # Run actual training via train_network()
        # Extract metrics (recon loss, sparsity)
```

### No Breaking Changes

The original `train/training.py` remains unchanged. The NAS system:
- Uses existing `TrainingConfig`, `LossWeights`, `TrainSettings` schemas
- Calls existing `train_network()` function
- Reads data from existing `data/examples/ODE.py` datasets
- Stores results in new `/nas_results/` directory

## Next Steps

1. **Deploy MCP endpoint** for live paper database integration
2. **Add parallel execution** for multi-GPU training support
3. **Integrate optimization algorithms**: add SMBO, CMA-ES options
4. **Add visualization**: tensorboard/wandb support

## Testing

```bash
# Quick simulation test (no actual training)
python examples/nas_example.py --n 5

# Full session with real training
python examples/nas_example.py --real-training --n 3
```

Expected output shows:
- Trial-by-trial metrics
- Best configuration found
- Pareto-optimal architectures
