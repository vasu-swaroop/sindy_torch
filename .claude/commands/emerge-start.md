# /emerge-start - Start Emergent Search Session

Quick entry point for running emergent architecture search experiments. Wraps `/emerge` with sensible defaults and provides session tracking.

## Usage

```bash
/emerge-start [options]
```

## Options

- `--algo <type>`: Search algorithm (evolutionary, bayesian, random, grid, sindy_specific)
  - Default: evolutionary
- `--n-trials <N>`: Number of evaluations to run
  - Default: 50
- `--search-type <type>`: Search regime (basic, full, emergent, ultra_emergent)
  - basic: Standard NAS with minimal mutations
  - full: Full feature set including all mutation types
  - emergent: Strong emphasis on layer birth/death and operator swaps
  - ultra_emergent: Maximum novelty seeking (all mutation types active)
- `--objective <metric>`: Optimization target
  - reconstruction_loss: Minimize autoencoder error (default)
  - sparsity_ratio: Maximize SINDy coefficient sparsity
  - combined: Balance both metrics

## Examples

### Quick emergent search with defaults
```bash
/emerge-start
# Runs evolutionary search for 50 trials with full emergent features
```

### Custom algorithm and objectives
```bash
/emerge-start --algo bayesian --n-trials 100 --objective sparsity_ratio
```

### Ultra-emergent exploration
```bash
/emerge-start --search-type ultra_emergent --n-trials 200
```

### Grid search with emergent mutations (baseline comparison)
```bash
/emerge-start --algo grid --search-type basic --n-trials 64
```

## Session Output

When run, creates:
1. **Experiment record** in `nas_experiments.db`
2. **Results summary** printed to stdout:
   ```
   === Emergent Architecture Search Session ===
   Algorithm: evolutionary
   Search Type: emergent
   Trials: 50

   === Results Summary ===
   Best Configuration Found:
     latent_dim: 6
     poly_order: 2
     ae_widths_0: [256, 128, 64]
     activation: tanh
     include_sine: True
     skip_connections: [(0, 2)]

   Metrics:
     Reconstruction Loss: 0.324512
     Sparsity Ratio: 78.4%
     Emergence Score: highly_emergent (score=5)

   Top 5 Configurations by Reconstruction Loss:
     Rank | ID    | Latent Dim | Poly Order | Recon Loss | Sparsity
     -----|-------|------------|------------|------------|----------
       1  | exp_7 | 6          | 2          | 0.324512   | 78.4%
       2  | exp_23| 8          | 1          | 0.351209   | 82.1%
       ...
   ```

## Implementation Details

The command:
1. Initializes `EmergentSearchAgent` with selected mutation rates
2. Runs trials, logging to database via `ExperimentTracker`
3. After completion, aggregates results from search algorithm history
4. Evaluates emergence score of best architecture
5. Outputs formatted summary report

## Mutation Rate Mapping by Search Type

| Search Type | Layer Birth | Layer Death | Operator Swap | Latent Interactions | Compression |
|-------------|-------------|-------------|---------------|---------------------|-------------|
| basic       | 0.1         | 0.1         | 0.15          | 0.05                | 0.05        |
| full        | 0.2         | 0.15        | 0.25          | 0.1                 | 0.1         |
| emergent    | 0.3         | 0.25        | 0.4           | 0.2                 | 0.15        |
| ultra_emergent | 0.4      | 0.35        | 0.5           | 0.3                 | 0.25        |
