# /architect - Architecture Visualization and Comparison

Visualize and compare NAS search results through text-based architecture diagrams, Pareto frontier analysis, and operator importance ranking.

## Usage

```bash
/architect [options]
```

## Options

- `--run <name>`: Experiment run name to analyze
- `--id <N>`: Specific experiment ID from database
- `--compare <ID1>,<ID2>,...`: Compare multiple experiments
- `--pareto`: Show Pareto frontier (reconstruction loss vs complexity)
- `--operators`: Display operator importance rankings from SINDy coefficients
- `--diagram`: Generate text-based architecture diagram (DOT format compatible)
- `--output <file>`: Save output to file

## Features

### Architecture Diagrams

Generates ASCII/text diagrams showing network topology:

```
=== Architecture Diagram: Experiment #15 ===
Latent Dimension: 8, Poly Order: 2

Encoder Path:
  Input (100) -> Linear(100->256) -> ReLU -> Linear(256->128) -> ReLU
                     |                                            |
                     +----------------[Skip]----------------------+
                              v
                   Linear(128->64) -> ReLU -> Latent (8)

Latent Interaction: None

Decoder Path:
  Latent (8) -> Linear(8->64) -> ReLU -> Linear(64->128) -> ReLU
                     |                                            |
                     +----------------[Skip]----------------------+
                                          v
                       Linear(128->256) -> ReLU -> Output (100)

SINDy Library:
  - Constant term
  - Linear terms (z_0, z_1, ..., z_7)
  - Polynomial degree 2 terms (combinations of latents)
  - Include sine: YES
  - Include exp: NO
```

### Pareto Frontier Visualization

Displays the trade-off between reconstruction accuracy and model complexity:

```
=== Pareto Frontier ===
(Reconstruction Loss vs. Sparsity Ratio)

        |
  Best  |          * (ID:7,   recon: 0.32, sparsity: 78%)
  Acc   |      *           *
  Score |             *  (ID:15)
   ^    |                 *
   |    |                     * (ID:42)
   |----|----------------------------
       Low                    High
          Complexity (fewer active terms)

Pareto-Optimal Configurations: 3 of 47 evaluated
```

### Operator Importance Ranking

Analyzes SINDy coefficients to show which operators are most important:

```
=== Operator Importance Ranking ===

Rank | Operator | Active Coeffs | Max |Avg Coeff
-----|----------|---------------|------|----------
  1  | linear   |      47/48    | 2.34 | 0.89
  2  | x^2      |       8/28    | 1.12 | 0.31
  3  | sine     |      12/48    | 0.98 | 0.24
  4  | exp      |       0/48    | 0.00 | 0.00
  5  | x^3      |       3/56    | 0.67 | 0.09

Observation: SINE terms contribute significantly, EXP terms are unused.
```

### Multi-Experiment Comparison

When comparing multiple experiments:

```
=== Experiment Comparison ===
Comparing IDs: 7, 15, 42

+--------+-------------+------------+---------------+--------------+
| Exp ID | Latent Dim  | Poly Order | Recon Loss    | Sparsity     |
+--------+-------------+------------+---------------+--------------+
|   7    |     6       |     2      |   0.324512    |   78.4%      |
|  15    |     8       |     2      |   0.351209    |   82.1%      |
|  42    |     4       |     1      |   0.512847    |   91.2%      |
+--------+-------------+------------+---------------+--------------+

Analysis:
- Experiment 7 achieves best reconstruction (lowest loss)
- Experiment 42 is most sparse but sacrifices accuracy
- Experiment 15 offers balanced trade-off
```

## Examples

### View Pareto frontier for recent experiments
```bash
/architect --pareto --run "lorenz_search"
```

### Generate architecture diagram for best model
```bash
/architect --id 7 --diagram > architecture_7.txt
```

### Compare multiple configurations
```bash
/architect --compare 7,15,42 --operators
```

### Full analysis with all features
```bash
/architect --run recent_searches --pareto --operators --output report.txt
```

## DOT Format Output

When `--diagram` is used, output is compatible with Graphviz:

```dot
digraph Architecture {
    rankdir=LR;
    node [shape=box];

    input [label="Input (100)"];
    h1 [label="Linear(100->256)\nReLU"];
    h2 [label="Linear(256->128)\nReLU"];
    bottleneck [label="Linear(128->64)\nLatent(8)"];

    input -> h1;
    h1 -> h2;
    h2 -> bottleneck;

    // Skip connection
    h1 -> bottleneck [style=dashed];
}
```

## Code Location

- Diagram generation: `nas/architect.py` (creates ArchitectureVisualizer class)
- Pareto analysis: `nas/comparison.py` (ArchitectureComparator.compare_sparsity_vs_accuracy)
- Operator ranking: Uses model.sindy.coefficients and feature library names
