Run Neural Architecture Search with specified algorithm.

Usage examples:
- Run random search for 50 trials on basic SINDy architecture: `nas-start-search --algo random --n-trials 50 --search-type basic`
- Run Bayesian optimization with custom objective: `nas-start-search --algo bayesian --objective sparsity_ratio --n-trials 100`
- Run evolutionary search and show Pareto front: `nas-start-search --algo evolutionary --show-par`
