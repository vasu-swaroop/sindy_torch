# /test - NAS Module Test Suite

Comprehensive validation of NAS integration including:
- Import tests for all NAS modules
- Search space validation
- Algorithm correctness testing
- Database operations verification
- Integration with SINDyAE training pipeline

## Usage

```bash
/test [options]
```

## Options

- `--verbose, -v`: Show detailed test output
- `--filter <pattern>`: Run only tests matching pattern
- `--nas-module`: Run all NAS module tests
- --model-integration`: Test model checkpoint loading
- `--db-only`: Run only database-related tests
- `--algorithms`: Focus on search algorithm tests

## Test Categories

### 1. Import Tests
Validates that all NAS modules can be imported without errors:
```python
from nas.search_algorithms import *
from nas.agent import NASAgent, AgentConfig
from nas.experiment_tracker import ExperimentTracker
from nas.memory_bank import ContextualMemoryBank
from nas.emergent_search import EmergentSearchAgent
```

### 2. Search Space Validation
Ensures search spaces sample valid configurations:
- Latent dimension within bounds [2, 64]
- Polynomial order is integer in [1, 5]
- All boolean flags are properly typed
- Width configurations are non-empty lists

### 3. Algorithm Correctness Tests

**Grid Search:**
```python
# Enumerates complete discrete space
grid = GridSearch(search_space)
configs = [grid.suggest(i) for i in range(len(grid.grid_configs))]
assert len(set(configs)) == len(grid.grid_configs)
```

**Random Search:**
```python
# Produces diverse configs across multiple samples
random_search = RandomSearch(search_space, n_suggestions=50)
configs = [random_search.suggest(i) for i in range(50)]
assert len(set(configs)) > 10  # Diversity check
```

**Bayesian Optimization:**
```python
# Produces decreasing loss trend after warmup
bayes = BayesianOptimization(search_space, n_init=5)
metrics_history = []
for i in range(30):
    config = bayes.suggest(i)
    metrics_history.append(simulate_training(config))

# Check improvement trend in last half
mid = len(metrics_history) // 2
early_avg = sum(metrics_history[:mid]) / mid
late_avg = sum(metrics_history[mid:]) / (len(metrics_history) - mid)
assert late_avg < early_avg  # Should improve
```

**Evolutionary Search:**
```python
# Finds better configs over generations
evo = EvolutionarySearch(search_space, population_size=20)
best_scores = []
for gen in range(10):
    config = evo.suggest(gen * 20)
    score = simulate_training(config)
    evo.record_result(config, {'reconstruction_loss': score})
    best_scores.append(evo.best_score)

# Check monotonic improvement in elites
assert max(best_scores[-3:]) < min(best_scores[:3])
```

### 4. Database Operations Tests

**Experiment CRUD:**
```python
tracker = ExperimentTracker("test_nas_experiments.db")
exp_id = tracker.create_experiment(
    name="test_exp",
    base_config={"dataset": "lorenz"},
    architecture_config={"latent_dim": 8, "poly_order": 2}
)

record = tracker.get_experiment(exp_id)
assert record.name == "test_exp"
assert record.architecture_config['latent_dim'] == 8

tracker.update_metrics(exp_id, {'reconstruction_loss': 0.5})
record = tracker.get_experiment(exp_id)
assert record.metrics['reconstruction_loss'] == 0.5

tracker.set_status(exp_id, 'completed')
records = tracker.list_experiments(status='completed')
assert any(r.id == exp_id for r in records)
```

**Query Results:**
```python
# Top experiments by metric
best = tracker.get_best_experiments('reconstruction_loss', n=10)
assert len(best) <= 10

# Search by architecture
matching = tracker.search_by_architecture({'latent_dim': 8})
assert all(r.architecture_config['latent_dim'] == 8 for r in matching)
```

### 5. SINDyAE Integration Tests

**Checkpoint Loading:**
```python
import torch
from models.autoencoder import create_sindy_ae_config, SINDyAE

# Create and save model
config = create_sindy_ae_config(input_dim=100, latent_dim=6)
model = SINDyAE(config)
torch.save({'model_state_dict': model.state_dict()}, 'test_model.pt')

# Load checkpoint in NAS context
result = analyze_model_checkpoints('test_model.pt')
assert result['has_model_params']
```

**Coefficient Extraction:**
```python
coeffs = model.sindy.coefficients
library_names = model.sindy_feature_library.names if hasattr(model, 'sindy_feature_library') else None
# Verify coefficient shape matches library size
assert coeffs.shape[0] == model.sindy.library_size
```

## Running Tests

```bash
# Run all tests
/test

# Run only algorithm tests
/test --algorithms

# Run with verbose output
/test -v

# Filter to specific test
/test --filter "test_grid_search"
```

## Test Output Format

```
test_import_all_modules ..................................... PASSED
test_search_space_sampling_basic ............................ PASSED
test_grid_search_completeness ............................... PASSED
test_random_search_diversity ................................ PASSED
test_bayesian_optimization_improvement ...................... PASSED
test_evolutionary_search_convergence ......................... PASSED
test_experiment_crud_operations ............................. PASSED
test_query_best_experiments ................................. PASSED
test_architecture_search_queries ............................ PASSED

----------------------------------------------------------------------
Ran 9 tests in 2.341s

OK
```

## Code Coverage Target

- All NAS modules: >80% line coverage
- Search algorithms: >90% branch coverage
- Database operations: 100% CRUD paths covered
