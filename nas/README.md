# Neural Architecture Search (NAS) Agent for SINDy Model Discovery

A modular, framework-agnostic architecture search system for automatic model discovery in SINDy (Sparse Identification of Nonlinear Dynamics).

## Overview

Automated architecture exploration with **agentic orthogonal exploration** - discovering novel research directions beyond simple hyperparameter sweeps.

### Modular Architecture (v0.2+)

```
nas/
├── core/              # Pure algorithms (no external deps)
│   ├── base.py       # HyperparameterRange, SearchSpace, BaseSearchAlgorithm
│   └── algorithms.py # All search algorithm implementations
├── spaces/           # Predefined search spaces
│   └── sindy_spaces.py # Basic, Full, Classification, Emergent spaces
├── storage/          # SQLite experiment tracking
│   └── experiment_tracker.py
├── adapters/sindy/   # Training backend adapters
│   ├── interface.py      # Abstract interfaces
│   └── pytorch_trainer.py # PyTorch SINDyAE implementation
├── execution/        # High-level agent orchestration
│   └── agent.py
└── legacy/           # Backward-compatible exports (deprecated)
    ├── search_algorithms.py
    ├── experiment_tracker.py
    └── agent.py
```

## Quick Start

## Quick Start

### Using Modern Modular Structure (v0.2+)

```python
from nas.core import SearchSpace, HyperparameterRange
from nas.execution import NASAgent, AgentConfig
from nas.spaces import SINDySearchSpaces

# Basic search with orthogonal exploration capability
search_space = SearchSpaceFactory.create_sindy_basic()
agent_config = AgentConfig(
    search_algorithm='random',
    n_trials=50
)

agent = NASAgent(search_space, agent_config)
for result in agent.run():
    print(f"Trial {result.trial_id}: loss={result.metrics['reconstruction_loss']:.4f}")

# After search: explore orthogonal directions
integrator = NASPaperIntegrator(PaperReferralClient())
orthogonal_dirs = integrator.get_research_direction_suggestions(
    agent.get_best_config(),
    search_progress=1.0
)
```

## Key Features

### 1. Multiple Search Algorithms

| Algorithm | Best For | Use Case |
|-----------|----------|----------|
| **GridSearch** | Small spaces | Exhaustive enumeration |
| **RandomSearch** | Large continuous | Fast baseline exploration |
| **BayesianOptimization** | Budget-constrained | Fewer trials, smarter sampling |
| **EvolutionarySearch** | Complex landscapes | Selection + crossover + mutation |

### 2. Orthogonal Exploration (Agentic)

Beyond simple sweeps: discovers **novel research directions** via:
- Paper referral integration (MCP connection for arXiv/Semantic Scholar)
- Citation graph exploration
- Research direction suggestions based on current findings

```python
from nas.paper_referral import NASPaperIntegrator, PaperReferralClient

# Get orthogonal exploration suggestions
integrator = NASPaperIntegrator(PaperReferralClient())
directions = integrator.explore_orthogonal_directions(
    current_focus=["SINDy", "autoencoder"],
    n_directions=5
)

# Possible outputs:
# - Neural ODE formulations of SINDy
# - Transformer-based feature extraction
# - Sparse latent dynamics with VQ-VAE
```

### 3. Interactive Agent Management

Track and guide agents via:
- Comment/prod system for steering exploration
- Real-time progress dashboard
- Suggestion generation from user feedback

## Components Overview

```
nas/
├── __init__.py              # Public API exports
├── README.md                # This file
├── experiment_tracker.py    # SQLite tracking system
├── search_algorithms.py     # Search strategies
├── agent.py                 # Experiment orchestration
├── git_utils.py             # Git workflow automation
├── comparison.py            # Pareto analysis & metrics
├── paper_referral.py        # MCP paper integration & orthogonal exploration
└── dashboard.py             # Interactive progress tracking

# Example search space factories:
SearchSpaceFactory.create_sindy_basic()      # 4/8/16 dim, poly 1-2
SearchSpaceFactory.create_sindy_full()       # + network widths
SearchSpaceFactory.create_classification()   # With classification head
```

## Complete Workflow

### Step 1: Define Search Space

```python
from nas.search_algorithms import SearchSpace, HyperparameterRange

search_space = SearchSpace(
    name="custom_search",
    hyperparameters={
        'latent_dim': HyperparameterRange(values=[4, 8, 16]),
        'poly_order': HyperparameterRange(values=[1, 2, 3]),
        'ae_widths_0': HyperparameterRange(min_val=32, max_val=256, log_scale=True),
        'include_sine': HyperparameterRange(values=[True, False])
    }
)
```

### Step 2: Configure and Run Agent

```python
from nas.agent import NASAgent, AgentConfig

config = AgentConfig(
    search_algorithm='evolutionary',  # or 'grid', 'random', 'bayesian'
    n_trials=100,
    objective_metric='reconstruction_loss'
)

agent = NASAgent(search_space, config)
results = list(agent.run())
```

### Step 3: Analyze Results

```python
from nas.comparison import ArchitectureComparator, MetricsDashboard

comparator = ArchitectureComparator(agent.tracker)
dashboard = MetricsDashboard(comparator)

# Get Pareto-optimal configurations
pareto = comparator.compare_sparsity_vs_accuracy()
print(f"Pareto-optimal configs: {len(pareto['pareto_front'])}")

# Generate report
report = dashboard.generate_summary_report()
print(report)
```

### Step 4: Orthogonal Exploration

```python
from nas.paper_referral import NASPaperIntegrator, PaperReferralClient

integrator = NASPaperIntegrator(PaperReferralClient())

# Discover novel directions based on search results
orthogonal = integrator.explore_orthogonal_directions(
    current_focus=["SINDy", "autoencoder"],
    n_directions=10
)

for direction in orthogonal:
    print(f"{direction['direction']}: {direction['rationale']}")
```

## CLI Commands

Available skills/commands for NAS:

| Command | Description |
|---------|-------------|
| `nas-start-search` | Run search with specified algorithm |
| `nas-run-exp` | Run full experiment with auto-tracking |
| `nas-compare-par` | Show Pareto front of completed experiments |
| `nas-explore-orthogonal` | Discover orthogonal research directions |

## Git Workflow Integration

Each experiment gets a dedicated git branch:
```python
from nas.git_utils import GitWorkflow

workflow = GitWorkflow('.')

# Create branch for reproducibility
branch = workflow.create_experiment_branch(
    experiment_id=123,
    base_config_hash="abc123def"
)

# Cherry-pick successful experiments to master
workflow.cherry_pick_experiment(
    experiment_id=456,
    source_branch='exp_456_xyz'
)
```

## Metrics Tracked

**Per Experiment:**
- Reconstruction quality (MSE, MAE)
- SINDy losses (latent dynamics, input space)
- Sparsity metrics (L1 norm, active coefficients)
- Training statistics (epochs, timing)

**Cross-Experiment Analysis:**
- Pareto front (sparsity vs accuracy tradeoff)
- Architecture grouping (by latent_dim, poly_order)
- Statistical summaries (mean, std, confidence intervals)

## Best Practices

1. **Start with grid search** for small spaces (< 20 configs)
2. **Use Bayesian optimization** when trials are expensive (> 50)
3. **Always analyze Pareto front** - don't optimize single metric
4. **Leverage orthogonal exploration** after initial search completes
5. **Track git commits** per experiment for full reproducibility

## Example: Complete NAS Session

```bash
# Run Bayesian optimization on full SINDy search space
nas-run-exp full --n 100 --algo bayesian --objective sparsity_ratio

# After completion, see Pareto front
nas-compare-par --n-top 20

# Discover orthogonal research directions
nas-explore-orthogonal --iterations 10 --show-papers
```

## Comparison with auto-research

| Feature | auto-research | SINDy NAS |
|---------|---------------|----------|
| Goal | LLM code generation | Model discovery via architecture search |
| Search Space | Code modifications | Architectural hyperparameters |
| Evaluation | Test success | Reconstruction + sparsity metrics |
| Exploration | Random perturbations | Multiple algorithms + orthogonal directions |
| Tracking | Git branches | Git + SQLite + comparison framework |

## Related Work

- [SINDy](https://www.pnas.org/doi/10.1073/pnas.1517384114) - Brunton et al.
- [Auto-research](https://github.com/karpathy/autoresearch) - Karpathy
- [Neural Architecture Search Survey](https://arxiv.org/abs/2008.05515)

## Advanced: Custom Agent with Steering

```python
from nas.agent import NASAgent, AgentConfig
from nas.experiment_tracker import ExperimentTracker

# Create agent with custom search space
agent = NASAgent(my_search_space, my_config)

# Add comments to guide exploration (via CLI or API)
tracker = ExperimentTracker('nas_experiments.db')
agent_manager = AgentInteractionManager(tracker)

# Example: suggest exploring smaller latent dimensions
agent_manager.add_comment(
    experiment_id=5,
    comment="Focus on very low-dimensional latent spaces",
    suggestion_type='refocus'
)

# Get agent suggestions based on comments
suggestions = agent_manager.get_agent_suggestions(5)
```

## Tips for SINDy Model Discovery

1. **Start small**: Latent dim 4-8 is often sufficient
2. **Poly order 2** captures most dynamics adequately
3. **Include sine/exp terms** if physical system suggests oscillatory behavior
4. **Monitor sparsity ratio**: Target >50% for interpretability
5. **Compare Pareto front**: Find balance between accuracy and simplicity

## Next Steps: MCP Paper Integration

To connect to live paper databases via MCP:

1. Set up paper referral endpoint (see `paper_referral.py` template)
2. Configure API endpoint: `PAPER_REFERRAL_ENDPOINT=http://your-endpoint/mcp/papers`
3. Use `NASPaperIntegrator` for automated literature-aware exploration
