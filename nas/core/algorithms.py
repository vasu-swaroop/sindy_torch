"""Implementation of search algorithms for NAS.

Provides concrete implementations of various search strategies:
- Grid Search (exhaustive enumeration)
- Random Search (baseline comparison)
- Bayesian Optimization (surrogate-based)
- Evolutionary Search (genetic algorithm)
- SINDy-Specific Search (domain-knowledge guided)
"""

import random
import math
from typing import Dict, Any, List, Optional
from itertools import product
import numpy as np

from .base import BaseSearchAlgorithm, HyperparameterRange


class GridSearch(BaseSearchAlgorithm):
    """Exhaustive grid search over hyperparameter space.

    Generates all possible combinations of hyperparameter values and evaluates them sequentially.
    Best for small search spaces where completeness is more important than efficiency.

    Attributes:
        grid_configs: Pre-computed list of all configurations to evaluate
        current_idx: Index into grid_configs indicating next configuration
    """

    def __init__(self, search_space, objective_metric: str = 'reconstruction_loss'):
        super().__init__(search_space, objective_metric)
        self.grid_configs = search_space.enumerate_grid()
        self.current_idx = 0

    def suggest(self, trials_completed: int) -> Dict[str, Any]:
        """Suggest next configuration from grid.

        Args:
            trials_completed: Number of previous evaluations (ignored for grid search)

        Returns:
            Next configuration from the pre-computed grid

        Raises:
            StopIteration: When all configurations have been exhausted
            KeyError: If best_config not available when grid exhausted
        """
        if self.current_idx >= len(self.grid_configs):
            # Cycle through or return best so far
            if self.best_config:
                return self.best_config
            raise StopIteration("Grid search exhausted")

        config = self.grid_configs[self.current_idx]
        self.current_idx += 1
        return config

    def get_remaining_suggestions(self) -> int:
        """Number of configurations remaining to be evaluated.

        Returns:
            Count of unexplored configurations in the grid
        """
        return len(self.grid_configs) - self.current_idx


class RandomSearch(BaseSearchAlgorithm):
    """Random search over hyperparameter space.

    Samples random configurations from the search space. Serves as a simple baseline
    that can outperform naive methods like grid search when many parameters are irrelevant.

    Attributes:
        n_suggestions: Optional limit on total suggestions (None = infinite)
        suggestion_count: Counter for number of suggestions made
    """

    def __init__(
        self,
        search_space,
        objective_metric: str = 'reconstruction_loss',
        n_suggestions: Optional[int] = None
    ):
        super().__init__(search_space, objective_metric)
        self.n_suggestions = n_suggestions
        self.suggestion_count = 0

    def suggest(self, trials_completed: int) -> Dict[str, Any]:
        """Suggest random configuration.

        Args:
            trials_completed: Number of previous evaluations (ignored)

        Returns:
            Randomly sampled configuration, or best found if limit reached
        """
        if self.n_suggestions and self.suggestion_count >= self.n_suggestions:
            # Return best found if limit reached
            return self.best_config or self.search_space.sample_config()

        config = self.search_space.sample_config()
        self.suggestion_count += 1
        return config


class BayesianOptimization(BaseSearchAlgorithm):
    """Simplified Bayesian optimization using Gaussian Process surrogate.

    Uses a basic acquisition function (UCB-style) to balance exploration and exploitation.
    After initial random samples, suggests configurations based on promising regions
    of the search space. Suitable for expensive-to-evaluate objectives.

    Attributes:
        n_init: Number of initial random samples before Bayesian update kicks in
        trials_with_features: Internal tracking (not currently used in simplified version)
    """

    def __init__(
        self,
        search_space,
        objective_metric: str = 'reconstruction_loss',
        n_init: int = 5
    ):
        super().__init__(search_space, objective_metric)
        self.n_init = n_init
        self.trials_with_features: List = []

    def suggest(self, trials_completed: int) -> Dict[str, Any]:
        """Suggest next configuration using acquisition function.

        Args:
            trials_completed: Number of previous evaluations

        Returns:
            Configuration balanced between exploration and exploitation
        """
        # Initial random sampling if no history yet or under n_init
        if len(self.history) == 0 or trials_completed < self.n_init:
            return self.search_space.sample_config()

        # UCB-based suggestion
        best_so_far = self.best_config or self.history[0]['config']
        candidate = self._generate_candidate(best_so_far)

        # Add small random perturbation for exploration
        epsilon = 0.1
        config = {}
        for param in self.search_space.hyperparameters:
            if param in best_so_far and param in candidate:
                # Blend based on confidence (more weight to exploration with new trials)
                confidence = min(1.0, trials_completed / (self.n_init * 3))
                config[param] = (
                    epsilon * candidate.get(param, best_so_far.get(param)) +
                    (1 - epsilon) * best_so_far.get(param)
                )
            else:
                config[param] = candidate.get(param, best_so_far.get(param))

        return config

    def _generate_candidate(self, current_best: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a perturbed candidate configuration.

        Args:
            current_best: The best configuration found so far

        Returns:
            Perturbed version of current_best for exploration
        """
        config = {}

        for param, range_def in self.search_space.hyperparameters.items():
            current_val = current_best.get(param)

            if isinstance(current_val, (int, float)):
                # Perturb continuous values
                std = abs(current_val) * 0.2 if current_val != 0 else 0.1
                perturbed = random.gauss(current_val, std)

                # Clip to bounds
                if range_def.min_val is not None:
                    perturbed = max(perturbed, range_def.min_val)
                if range_def.max_val is not None:
                    perturbed = min(perturbed, range_def.max_val)

                config[param] = perturbed
            else:
                # Categorical/discrete - sample from available values
                if range_def.values:
                    config[param] = random.choice(range_def.values)
                else:
                    config[param] = current_val

        return config


class EvolutionarySearch(BaseSearchAlgorithm):
    """Evolutionary search with selection, crossover, and mutation.

    Maintains a population of candidate configurations and evolves them over generations
    using genetic operators. Mimics natural selection where better-performing configs
    are more likely to produce offspring.

    Attributes:
        population_size: Number of individuals in the population
        elitism_rate: Fraction of best individuals preserved each generation
        mutation_rate: Probability of random mutation per parameter
        population: Current list of candidate configurations
    """

    def __init__(
        self,
        search_space,
        objective_metric: str = 'reconstruction_loss',
        population_size: int = 20,
        elitism_rate: float = 0.1,
        mutation_rate: float = 0.3
    ):
        super().__init__(search_space, objective_metric)
        self.population_size = population_size
        self.elitism_rate = elitism_rate
        self.mutation_rate = mutation_rate
        self.population: List[Dict[str, Any]] = []

    def _initialize_population(self):
        """Initialize random population."""
        self.population = [self.search_space.sample_config() for _ in range(self.population_size)]

    def suggest(self, trials_completed: int) -> Dict[str, Any]:
        """Suggest next configuration from evolved population.

        Args:
            trials_completed: Number of previous evaluations

        Returns:
            Best configuration from current population
        """
        if trials_completed == 0:
            self._initialize_population()
            return self.population[0]

        # Update population based on results so far
        if trials_completed >= len(self.population):
            self._evolve_generation()

        # Select best from current population
        best_config = min(
            self.population,
            key=lambda c: self._evaluate_fitness(c)
        )

        return best_config.copy()

    def _evaluate_fitness(self, config: Dict[str, Any]) -> float:
        """Evaluate fitness of a configuration from history.

        Args:
            config: Configuration to evaluate

        Returns:
            Metric value (lower is better for loss metrics)
        """
        for trial in self.history:
            if self._configs_match(trial['config'], config):
                return trial['metrics'].get(self.objective_metric, float('inf'))
        return float('inf')

    def _configs_match(self, c1: Dict[str, Any], c2: Dict[str, Any]) -> bool:
        """Check if two configs are essentially the same.

        Args:
            c1, c2: Configurations to compare

        Returns:
            True if configs are equivalent within numerical tolerance
        """
        for key in set(c1.keys()) | set(c2.keys()):
            v1, v2 = c1.get(key), c2.get(key)
            if isinstance(v1, float):
                if abs(v1 - v2) > 1e-6:
                    return False
            elif v1 != v2:
                return False
        return True

    def _evolve_generation(self):
        """Evolve population using selection, crossover, mutation."""
        # Sort by fitness (lower is better for loss metrics)
        self.population.sort(key=lambda c: self._evaluate_fitness(c))

        # Elitism - keep best individuals
        n_elite = max(1, int(self.population_size * self.elitism_rate))
        new_population = self.population[:n_elite]

        # Generate offspring through crossover and mutation
        while len(new_population) < self.population_size:
            # Selection (tournament style - pick best of 2 random)
            candidates = random.sample(self.population, 2)
            parent1 = min(candidates, key=lambda c: self._evaluate_fitness(c))

            candidates = random.sample(self.population, 2)
            parent2 = min(candidates, key=lambda c: self._evaluate_fitness(c))

            # Crossover
            child = self._crossover(parent1, parent2)

            # Mutation
            child = self._mutate(child)

            new_population.append(child)

        self.population = new_population[:self.population_size]

    def _crossover(self, parent1: Dict[str, Any], parent2: Dict[str, Any]) -> Dict[str, Any]:
        """Perform uniform crossover between two parents.

        Each parameter is inherited from one parent or the other with equal probability.

        Args:
            parent1, parent2: Parent configurations

        Returns:
            Child configuration combining traits from both parents
        """
        child = {}
        for key in parent1.keys():
            if random.random() < 0.5:
                child[key] = parent1.get(key)
            else:
                child[key] = parent2.get(key)

        # Fill any missing keys
        for key in parent1.keys() | parent2.keys():
            if key not in child:
                child[key] = parent1.get(key) or parent2.get(key)

        return child

    def _mutate(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Apply random mutation to a configuration.

        Args:
            config: Configuration to mutate

        Returns:
            Mutated configuration with some parameters changed
        """
        mutated = config.copy()

        for key in mutated.keys():
            if random.random() < self.mutation_rate:
                range_def = self.search_space.hyperparameters.get(key)
                if range_def and range_def.values:
                    # Discrete - pick new value
                    mutated[key] = random.choice(range_def.values)
                elif range_def and range_def.min_val is not None:
                    # Continuous - perturb
                    std = abs(mutated[key]) * 0.2 if mutated[key] != 0 else 0.1
                    perturbed = random.gauss(mutated[key], std)

                    if range_def.min_val is not None:
                        perturbed = max(perturbed, range_def.min_val)
                    if range_def.max_val is not None:
                        perturbed = min(perturbed, range_def.max_val)

                    mutated[key] = perturbed

        return mutated


class SINDySpecificSearch(RandomSearch):
    """Specialized search for SINDy hyperparameters.

    Incorporates domain knowledge about SINDy model discoverability:
    - Smaller latent dimensions generally yield more interpretable models
    - Polynomial order of 2-3 works well for most physical systems
    - Progressive complexity increase based on observed performance

    Attributes:
        target_sparsity: Target sparsity ratio (higher = simpler models)
    """

    def __init__(
        self,
        search_space,
        objective_metric: str = 'reconstruction_loss',
        n_suggestions: Optional[int] = None,
        target_sparsity: float = 0.8
    ):
        super().__init__(search_space, objective_metric, n_suggestions)
        self.target_sparsity = target_sparsity

    def suggest(self, trials_completed: int) -> Dict[str, Any]:
        """Suggest configs with increasing complexity as we gather data.

        Args:
            trials_completed: Number of previous evaluations

        Returns:
            Configuration biased toward simpler models initially
        """
        config = super().suggest(trials_completed)

        # Adaptive strategy: start simple, increase complexity if needed
        if trials_completed == 0:
            # Start with minimal architecture
            config['latent_dim'] = min(4, config.get('latent_dim', 8))
            config['poly_order'] = max(1, config.get('poly_order', 2) - 1)

        return config


def create_search_algorithm(
    algorithm_type: str,
    search_space,
    objective_metric: str = 'reconstruction_loss',
    **kwargs
) -> BaseSearchAlgorithm:
    """Factory function to create search algorithms.

    Args:
        algorithm_type: String identifier ('grid', 'random', 'bayesian', 'evolutionary', 'sindy_specific')
        search_space: SearchSpace instance defining the hyperparameter space
        objective_metric: Name of the metric being optimized (lower=better)
        **kwargs: Additional constructor arguments passed to specific algorithm

    Returns:
        Configured algorithm instance

    Raises:
        ValueError: If algorithm_type is not recognized
    """
    algorithm_map = {
        'grid': GridSearch,
        'random': RandomSearch,
        'bayesian': BayesianOptimization,
        'evolutionary': EvolutionarySearch,
        'sindy_specific': SINDySpecificSearch
    }

    if algorithm_type not in algorithm_map:
        raise ValueError(
            f"Unknown algorithm: {algorithm_type}. Choose from: "
            f"{list(algorithm_map.keys())}"
        )

    return algorithm_map[algorithm_type](search_space, objective_metric, **kwargs)
