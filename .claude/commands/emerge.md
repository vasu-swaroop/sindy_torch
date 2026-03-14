# /emerge - Emergent Architecture Search Agent

Agentic NAS that discovers non-traditional architectures per emergent architecture vision. Runs discovery of emergent neural architectures through layer birth/death, operator-level mutation, and exotic latent structures.

## Usage

```bash
/emerge [options]
```

## Core Agentic Loop (per emergent_architecture.md)

```python
agent_cycle = {
    "propose": generate_emergent_arch(),      # Non-standard structures
    "train": train_sindy_ae(config),          # Evaluate via training
    "evaluate": extract_metrics(),             # Stability, accuracy, sparsity
    "analyze": identify_bottlenecks(),         # Prune unused capacity
    "mutate": structural_change()              # Layer birth/death, operator swap
}
```

## Options

- `--n-trials <N>`: Number of architectures to evaluate (default: 30)
- `--mutation-rate <R>`: Probability of emergent mutation per trial (default: 0.5)
- `--seed <N>`: Random seed for reproducibility
- `--search-type <type>`: basic, full, or ultra-emergent search regimes
- `--objective <metric>`: Optimization metric (reconstruction_loss, sparsity_ratio, combined)

## Features

### Dynamic Layer Addition/Removal
- **EmergentLayerBirth**: Adds new hidden layer by splitting width sequence
- **EmergentLayerDeath**: Removes redundant/narrow layers for compression

### Operator-Level Mutation
- Swaps activation functions: relu -> tanh -> sin -> exp, etc.
- Supports 13+ operator types including trigonometric and exponential functions

### Exotic Latent Structures
- **Multiplicative interactions**: z_3 = z_1 * z_2
- **Gated interactions**: z_3 = z_1 * sigmoid(z_2)
- **Coupled dynamics**: dz/dt terms involving latent products

### Architectural Compression
- Compresses under sparsity pressure
- Reduces latent dimension when high sparsity achieved
- Maintains functionality while reducing complexity

## Implementation

Uses `nas.emergent_search.EmergentSearchAgent` which wraps standard search algorithms with custom mutation operators:

```python
from nas.emergent_search import create_emergent_agent, EmergentMutationConfig
from nas.search_algorithms import SearchSpaceFactory

search_space = SearchSpaceFactory.create_sindy_full()
mutation_config = EmergentMutationConfig(
    layer_birth_rate=0.2,
    operator_swap_rate=0.25,
    latent_interaction_rate=0.1
)

agent = create_emergent_agent(search_space, mutation_config=mutation_config)

# Run emergent search iterations
for i in range(num_trials):
    arch = agent.propose_emergent_architecture()
    mutated = agent.mutate_architecture(arch, force_emergent=True)
    # Train and evaluate...
```

## Examples

### Basic emergent search
```bash
/emerge --n-trials 50 --mutation-rate 0.3
```

### Ultra-emergent regime (explore maximum novelty)
```bash
/emerge --search-type ultra-emergent --n-trials 100
```

### Optimize for sparsity
```bash
/emerge --objective sparsity_ratio --n-trials 80
```

## Emergence Assessment

Each proposed architecture receives an emergence score:
- **highly_emergent** (score >= 4): Multiple emergent properties
- **moderately_emergent** (score 2-3): Some structural novelty
- **baseline_architecture**: Standard template-based config

Properties tracked:
- Non-sequential paths
- Operator compositions
- Adaptive connectivity
- Skip connections
- Unconventional latent interactions
- Ultra-compression regimes
