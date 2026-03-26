# Orthogonal Experiment Manager Design

## Summary

The orthogonal experiment manager implements systematic rotation across multiple NAS strategies. Each strategy optimizes one architectural dimension independently, exposing which dimensions yield the largest improvements.

## Motivation

Current SINDy autoencoder NAS struggles with hyperparameter sensitivity because:
- Single-dimensional optimization misses synergistic effects
- Manual dimension switching leads to incomplete exploration
- No quantitative measure of which architectural aspects improve results

An orthogonal manager solves this by rotating through dimensions, measuring each contribution separately.

## Approach

### Core Design Principle

**Orthogonality**: Mutate one architectural dimension at a time while holding all others constant. This isolates the effect of each mutation type and prevents confounding variables.

### Architectural Overview

```
ortho_search/
├── manager.py              # OrthogonalExperimentManager orchestrator
├── strategies/             # Dimension-specific NAS strategy wrappers
│   ├── __init__.py
│   ├── base.py           # AbstractStrategy base class
│   ├── latent_dim.py     # Latent/search space dimension
│   ├── network_topology.py  # AE architecture dimension
│   ├── operator_algebra.py  # SINDy library/operator dimension
│   └── emergent_features.py # Gating/skip connections dimension
└── metrics/              # Post-run analysis tools
    └── impact_reporter.py # Dimension contribution tracking
```

## Components

### OrthogonalDimension Enum

Classifies four search dimensions:

- `LATENT_DIMS`: latent_dim, poly_order, SINDy terms (SINE, EXP, TAN)
- `NETWORK_TOPOLOGY`: AE widths, depth, skip connections
- `OPERATOR_ALGEBRA`: Activation functions, symbolic operations
- `EMERGENT_FEATURES`: Gating, multiplicative latents, compression

### OrthogonalExperimentManager

Primary orchestrator handling strategy rotation. Key responsibilities:

| Method | Purpose |
|--|--|
| `__init__(strategies, max_per_dim, plateau_threshold)` | Initialize 4 strategy instances |
| `start_rotation()` | Begin cycling through dimensions |
| `suggest_next_experiment(hypothesis=None)` | Request mutated config from current dimension's strategy |
| `record_result(dimension: OrthogonalDimension, metrics: dict)` | Log experiment results |
| `get_dimension_impact()` | Compute which dimension contributed most to final result |

**Rotation Logic:**

1. Current strategy remains active unless either condition met:
   - Max experiments reached for that dimension (default: 15)
   - Plateau detected (<5% improvement over 3 consecutive iterations)
2. On rotation, move to next dimension in round-robin order
3. When all dimensions have rotated at least twice, mark complete

### Strategy Wrappers

Each strategy inherits from `AbstractStrategy` and wraps one NAS agent:

```python
class AbstractStrategy(Protocol):
    @abstractmethod
    def mutation(self, config: State) -> State:
        """Generate mutated config for this dimension."""
        pass
    
    @abstractproperty
    def dimension() -> DimensionType:
        """Return search dimension identifier."""
        pass

# Concrete implementations:
LatentDimStrategy          # Wraps IntelligentNASAgent
NetworkTopologyStrategy    # Custom mutation logic
OperatorAlgebraStrategy    # Wraps EmergentOperatorLibrarySearch
EmergentFeaturesStrategy   # Mixed mutations from nas.emergent_search
```

**Mutations per dimension:**

| Dimension | Examples of Mutations |
|--|--|
| `LATENT_DIMS` | Vary latent_dim (4,8,16), poly_order (1,2,3), toggle SINE/EXP/TAN terms |
| `NETWORK_TOPOLOGY` | Add/remove layers, adjust widths [64→128], insert skip connections |
| `OPERATOR_ALGEBRA` | Swap activation functions, add symbolic ops (sin/cos/reciprocal) |
| `EMERGENT_FEATURES` | Enable gating/multiplicative latents, architectural compression |

### Metrics Reporter

Tracks contribution of each dimension through:

- **Per-experiment logging**: Records metrics with dimension tag
- **Plateau detection**: Simple heuristic, tracks best result over rolling window
- **Impact scoring**: Post-run analysis computes relative improvement attributable to each dimension

```python
class ImpactReporter:
    def record_result(self, dim: str, loss: float): ...
    def check_plateau(self, dim: str) -> bool: ...
    def compute_impact_scores() -> Dict[str, float]: ...
```

## Data Flow

### Experiment Loop Sequence

```mermaid
sequenceDiagram
    participant M as OrthogonalExperimentManager
    participant S as StrategyWrapper
    participant T as TrainingExecution
    participant E as ImpactReporter
    
    M->>M: Select active dimension (round-robin)
    M->>S: suggestion_mutation(hypothesis=None)
    -Note S: Current strategy handles this dim only
    S-->>M: Return mutated config
    
    Note over M,T: Configure training with mutated args
    M->>T: train_sindy_ae(config, duration=5min)
    T-->>M: Return final metrics (recon_loss, sindy_loss)
    
    M->>E: record_result(dimension=current_dim, loss=recon_loss)
    E->>E: Check plateau condition for this dimension
    
    alt Plateau OR max experiments
        M->>M: Switch to next dimension
    else Not plateau
        Note over S,M: Try again with same dimension
    end
```

## Simplifications from Initial Spec

1. **No cross-dimension mutations** - Mutations affect only one dimension's variables, preserving orthogonal isolation
2. **No adaptive switching heuristics** - Fixed rotation rules (plateau + max experiments), no learned advisor agent yet
3. **Simple plateau detection** - Loss improvement below threshold over 3 iterations triggers rotation

Rationale: These keep implementation compact while delivering core value: systematic orthogonal exploration with clear per-dimension metrics.

## Usage Example

```python
from ortho_search import OrthogonalExperimentManager
from nas.spaces.sindy_spaces import SINDySearchSpaces

manager = OrthogonalExperimentManager(
    initial_config=SINDySearchSpaces.pendulum(),
    max_experiments_per_dim=15,
    plateau_threshold=0.05,  # Rotate if <5% improvement over 3 iterations
)

# Run search loop
best_config = None
for iteration, result in enumerate(manager.run(max_iterations=60)):
    print(f"Iteration {iteration}: dim={result.dimension}, loss={result.loss}")
    
    # Train SINDyAE with suggested config
    metrics = train_sindy_ae(result.config)
    manager.record_result(result.dimension, metrics)

# Post-run analysis
impacts = manager.get_dimension_impact()
print(f"Best latent_dims: {impacts[LATENT_DIMS]['best_loss']}")
print(f"Top contributor: {impacts['network_topology']['contribution_rank']}")
```

## Acceptance Criteria

- [x] Rotates through 4 dimensions in round-robin fashion
- [x] Detects plateau when no meaningful improvement over 3 iterations
- [x] Logs per-dimension best results and total impact scoring
- [ ] Module can be imported as `from nas.ortho_search import OrthogonalExperimentManager`

## Notes for Implementation

1. Keep class methods focused: separation of concerns between manager, strategies, metrics
2. Reuse existing NAS agent classes (IntelligentNASAgent, EmergentSearchAgent) rather than refactoring
3. Use dataclasses for config/spec representation to maintain type safety
4. Start with simple plateau detection; complex trend analysis can come later
