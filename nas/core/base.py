"""Base classes for NAS search algorithms."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


@dataclass
class HyperparameterRange:
    """Defines a range for hyperparameter search.

    Attributes:
        min_val: Minimum value (continuous search)
        max_val: Maximum value (continuous search)
        values: Discrete set of values to sample from
        log_scale: Whether to use logarithmic scale for continuous ranges
    """
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    values: Optional[List[Any]] = None
    log_scale: bool = False

    def sample(self, n: int = 1) -> Any:
        """Sample one or more values from this range.

        Args:
            n: Number of samples to draw

        Returns:
            Single value if n=1, list of values if n>1
        """
        import random
        import math

        if self.values is not None:
            sampled = random.sample(self.values, min(n, len(self.values)))
            return sampled if n > 1 else sampled[0]

        if self.min_val is None and self.max_val is None:
            raise ValueError("Must specify values or min/max bounds")

        if self.log_scale:
            samples = [10 ** random.uniform(
                math.log10(self.min_val),
                math.log10(self.max_val)
            ) for _ in range(n)]
        else:
            samples = [random.uniform(self.min_val, self.max_val) for _ in range(n)]

        return samples if n > 1 else samples[0]


@dataclass
class SearchSpace:
    """Defines the search space for NAS.

    Attributes:
        name: Unique identifier for this search space
        hyperparameters: Dictionary mapping param names to their ranges
        description: Human-readable description
    """
    name: str
    hyperparameters: Dict[str, HyperparameterRange]
    description: str = ""

    def sample_config(self) -> Dict[str, Any]:
        """Generate a random configuration from this search space.

        Returns:
            Dictionary mapping parameter names to values
        """
        config = {}
        for param, range_def in self.hyperparameters.items():
            config[param] = range_def.sample()
        return config

    def enumerate_grid(self) -> List[Dict[str, Any]]:
        """Generate all combinations (for exhaustive grid search).

        Returns:
            List of all possible configurations
        """
        from itertools import product

        # Convert ranges to lists of values
        param_values = {}
        for param, range_def in self.hyperparameters.items():
            if range_def.values is not None:
                param_values[param] = range_def.values
            elif range_def.min_val is not None and range_def.max_val is not None:
                # Discretize continuous ranges
                num_points = 5
                import math
                import numpy as np

                if range_def.log_scale:
                    points = [10 ** x for x in np.linspace(
                        math.log10(range_def.min_val),
                        math.log10(range_def.max_val),
                        num_points
                    )]
                else:
                    points = np.linspace(
                        range_def.min_val,
                        range_def.max_val,
                        num_points
                    ).tolist()
                param_values[param] = points
            else:
                raise ValueError(f"Cannot enumerate {param}: undefined range")

        # Generate all combinations
        keys = list(param_values.keys())
        grids = [param_values[k] for k in keys]

        configs = []
        for combination in product(*grids):
            config = dict(zip(keys, combination))
            configs.append(config)

        return configs


class BaseSearchAlgorithm(ABC):
    """Abstract base class for search algorithms.

    Subclasses must implement the suggest() method which returns
    the next hyperparameter configuration to evaluate.

    Attributes:
        search_space: The search space being explored
        objective_metric: Name of the metric being optimized
        history: List of all evaluated configurations and results
        best_config: Best configuration found so far
        best_score: Score of best configuration
    """

    def __init__(self, search_space: SearchSpace, objective_metric: str = 'reconstruction_loss'):
        self.search_space = search_space
        self.objective_metric = objective_metric
        self.history: List[Dict[str, Any]] = []
        self.best_config: Optional[Dict[str, Any]] = None
        self.best_score: float = float('inf')

    @abstractmethod
    def suggest(self, trials_completed: int) -> Dict[str, Any]:
        """Suggest next hyperparameter configuration.

        Args:
            trials_completed: Number of previous evaluations

        Returns:
            Dictionary of hyperparameters to evaluate
        """
        pass

    def record_result(
        self,
        config: Dict[str, Any],
        metrics: Dict[str, float]
    ):
        """Record the result of evaluating a configuration.

        Args:
            config: Configuration that was evaluated
            metrics: Dictionary of metric values from evaluation

        Side effects:
            Updates history and tracks best configuration
        """
        self.history.append({
            'config': config,
            'metrics': metrics,
            self.objective_metric: metrics.get(self.objective_metric, float('inf'))
        })

        # Update best if improved
        score = metrics.get(self.objective_metric, float('inf'))
        if score < self.best_score:
            self.best_score = score
            self.best_config = config.copy()

    def get_best_config(self) -> Optional[Dict[str, Any]]:
        """Get the best configuration found so far.

        Returns:
            Best hyperparameter configuration, or None if no results recorded
        """
        return self.best_config

    def get_all_results(self) -> List[Dict[str, Any]]:
        """Get all trial results recorded so far.

        Returns:
            List of dictionaries containing config and metrics for each trial
        """
        return self.history


class SearchAlgorithmFactory(ABC):
    """Abstract factory for creating search algorithms.

    Subclasses can override to create custom algorithm variants.
    The default implementation uses the standard algorithm implementations.
    """

    @classmethod
    @abstractmethod
    def get_algorithm_class(cls, algorithm_type: str):
        """Get the algorithm class for a given type."""
        pass

    @classmethod
    def create(cls, algorithm_type: str, **kwargs) -> BaseSearchAlgorithm:
        """Create a search algorithm instance.

        Args:
            algorithm_type: String identifier for algorithm variant
            **kwargs: Additional arguments passed to constructor

        Returns:
            Configured algorithm instance
        """
        algorithm_class = cls.get_algorithm_class(algorithm_type)
        return algorithm_class(**kwargs)
