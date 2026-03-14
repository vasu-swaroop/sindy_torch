# /analyze - Model Analysis and Equation Discovery

Analyze trained SINDyAE models to discover governing equations and perform model interpretation.

## Usage

```bash
/analyze --model <path_to_model_or_experiment_id>
/analyze --experiment <exp_name_or_id> [--best]
/analyze --database <db_path> --query "<sql_query>"
/analyze --equations --model <model_path> --dataset <dataset_name>
```

## Options

- `--model`: Path to model checkpoint (.pt file) or experiment ID
- `--experiment`: Search for experiments in nas_experiments.db by name or ID
- `--database`: Custom database path (default: nas_experiments.db)
- `--best`: Get best configuration by reconstruction loss
- `--equations`: Explicitly recover and display SINDy equations
- `--sparsity`: Show sparsity analysis of discovered coefficients
- `--dataset`: Dataset name for equation verification (sine, lorenz, etc.)

## Output Format

When analyzing a trained model, the command will:

1. **Query the database** for best configurations if experiment ID provided
2. **Load the checkpoint** and extract SINDy coefficients
3. **Print discovered equations** in readable form:
   ```
   dx/dt = -0.5*x + 1.2*y
   dy/dt = -0.8*y + 0.3*x*z
   dz/dt = -x*y + 0.6*z*(x^2)
   ```
4. **Sparsity analysis**: Active terms vs total possible terms

## Examples

### Analyze best experiment by reconstruction loss
```bash
/analyze --experiment "lorenz_search" --best
```

### Extract equations from specific model
```bash
/analyze --model nas_results/trial_42_lorenz/model.pt --equations
```

### Get coefficient sparsity analysis
```bash
/analyze --experiment 15 --sparsity
```

### Query database for experiments with high sparsity
```bash
/analyze --database nas_experiments.db --query "SELECT * FROM experiments WHERE json_extract(metrics, '$.sparsity_ratio') > 0.8"
```

## Implementation Details

The analysis extracts:
- SINDy coefficient matrix from `model.sindy.coefficients`
- Coefficient mask (for thresholded coefficients)
- Feature library names from `model.sindy_feature_library.names`
- Computes active term count based on masking

Sparsity is calculated as:
```python
active_terms = sum(1 for c in coefficients.flatten() if abs(c) > 0.01)
total_terms = coefficients.numel()
sparsity_ratio = 1 - (active_terms / total_terms)
```

## Code Location

- Core analysis logic: `nas/emergent_search.py` (EmergentAnalysisTools class)
- Equation formatting: Command implementation
- Database queries: `nas/experiment_tracker.py`
