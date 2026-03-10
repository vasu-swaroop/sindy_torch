"""Search algorithms for Neural Architecture Search.

DEPRECATED: This module is deprecated and re-exports from nas.core.*
Please use the new modular structure instead:
    from nas.core import GridSearch, RandomSearch, SearchSpace, etc.
    from nas.spaces import SINDySearchSpaces

Implements various search strategies for exploring hyperparameter space:
- Grid Search (exhaustive)
- Random Search
- Bayesian Optimization
- Evolutionary Search
"""

# Re-export from modular structure for backward compatibility
from nas.core.base import HyperparameterRange, SearchSpace, BaseSearchAlgorithm
from nas.core.algorithms import (
    GridSearch,
    RandomSearch,
    BayesianOptimization,
    EvolutionarySearch,
    SINDySpecificSearch,
    create_search_algorithm,
)

# Import SearchSpaceFactory for backward compatibility
from nas.spaces.sindy_spaces import SearchSpaceFactory, SINDySearchSpaces

__all__ = [
    'HyperparameterRange',
    'SearchSpace',
    'BaseSearchAlgorithm',
    'GridSearch',
    'RandomSearch',
    'BayesianOptimization',
    'EvolutionarySearch',
    'SINDySpecificSearch',
    'create_search_algorithm',
    'SearchSpaceFactory',
    'SINDySearchSpaces',
]
