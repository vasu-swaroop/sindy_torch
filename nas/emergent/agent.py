"""Emergent Search Agent for NAS.

Implements high-level agent orchestration for emergent architecture search:
- Dynamic mutation operator application
- Adaptive search strategy based on progress
- Integration with PyTorch SINDyAE training backend
"""
import random
import hashlib
from typing import Dict, Any, List, Optional, Iterator, Callable
from dataclasses import dataclass, field
from datetime import datetime

from nas.emergent.operators import (
    EmergentMutationConfig,
    EmergentMutationOperator,
    EmergentLayerBirth,
    EmergentLayerDeath,
    EmergentOperatorSwap,
    EmergentLatentInteraction,
    EmergentArchitecturalCompression,
    EmergentSINDyLibraryMutation,
    EmergentSkipConnection,
    EmergentOperatorLibrarySearch,
)


@dataclass
class SearchIterationResult:
    """Result of a single search iteration."""

    trial_id: int
    config: Dict[str, Any]
    metrics: Dict[str, float]
    is_better_than_best: bool = False
    mutation_applied: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class EmergentSearchConfig:
    """Configuration for emergent search agent."""

    # Mutation rates (probability per iteration)
    layer_birth_rate: float = 0.15
    layer_death_rate: float = 0.1
    operator_swap_rate: float = 0.2
    latent_interaction_rate: float = 0.08
    compression_rate: float = 0.05
    sindy_library_mutation_rate: float = 0.1
    skip_connection_rate: float = 0.05
    operator_composition_rate: float = 0.03

    # Search constraints
    max_hidden_layers: int = 8
    min_hidden_layers: int = 2
    min_latent_dim: int = 4
    max_latent_dim: int = 32
    min_poly_order: int = 1
    max_poly_order: int = 5

    # Adaptive search parameters
    convergence_threshold: float = 0.001  # Relative improvement threshold
    exploration_bonus_weight: float = 0.1  # Weight for exploring new mutations


class EmergentSearchAgent:
    """Agentic NAS for emergent architecture discovery.

    Core agentic loop:
    1. Propose emergent architecture via mutation operators
    2. Evaluate via training backend (PyTorch SINDyAE)
    3. Analyze results and identify bottlenecks
    4. Mutate further based on feedback

    Key features:
    - Dynamic layer addition/removal during search
    - Operator-level mutation (swap activations dynamically)
    - Exotic latent structures (multiplicative, gated interactions)
    - Architectural compression under sparsity pressure
    """

    def __init__(
        self,
        initial_config: Dict[str, Any],
        training_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        mutation_config: Optional[EmergentMutationConfig] = None,
        rng: Optional[random.Random] = None,
        seed: Optional[int] = None,
    ):
        """Initialize emergent search agent.

        Args:
            initial_config: Starting hyperparameter configuration
            training_fn: Training evaluation function that takes config and returns metrics
            mutation_config: Configuration for mutation operators
            rng: Random number generator (will create one if seed provided)
            seed: Random seed for reproducibility
        """
        self.initial_config = initial_config.copy()
        self.training_fn = training_fn

        # Initialize RNG
        if rng:
            self.rng = rng
        elif seed is not None:
            self.rng = random.Random(seed)
        else:
            self.rng = random.Random()

        # Configure mutation operators
        self.mutation_config = mutation_config or EmergentMutationConfig()

        # Create mutation operators (shared component names)
        self._init_mutation_operators()

        # Track search state
        self.current_config: Dict[str, Any] = self.initial_config.copy()
        self.results: List[SearchIterationResult] = []
        self.best_result: Optional[SearchIterationResult] = None
        self.trial_count = 0

        # Convergence tracking
        self._best_loss_history: List[float] = []

    def _init_mutation_operators(self):
        """Initialize all mutation operators."""
        self.mutation_operators: Dict[str, EmergentMutationOperator] = {
            "layer_birth": EmergentLayerBirth(component_name="ae_widths_0"),
            "layer_death": EmergentLayerDeath(component_name="ae_widths_0"),
            "operator_swap": EmergentOperatorSwap(),
            "latent_interaction": EmergentLatentInteraction(),
            "architectural_compression": EmergentArchitecturalCompression(),
            "sindy_library_mutation": EmergentSINDyLibraryMutation(),
            "skip_connection": EmergentSkipConnection(),
            "operator_composition": EmergentOperatorLibrarySearch(),
        }

    def _apply_random_mutation(self, config: Dict[str, Any]) -> tuple[Dict[str, Any], str]:
        """Apply a random mutation based on configured rates.

        Args:
            config: Current configuration to mutate

        Returns:
            Tuple of (mutated_config, applied_mutation_name)
        """
        mutated = config.copy()
        applied_operator = "none"

        # Layer birth/death
        if self.rng.random() < self.mutation_config.layer_birth_rate:
            op = self.mutation_operators["layer_birth"]
            if op.validate(mutated):
                mutated = op.mutate(mutated, self.rng)
                applied_operator = "layer_birth"

        elif self.rng.random() < self.mutation_config.layer_death_rate:
            op = self.mutation_operators["layer_death"]
            if op.validate(mutated):
                mutated = op.mutate(mutated, self.rng)
                applied_operator = "layer_death"

        # Operator swap (activation function change)
        elif self.rng.random() < self.mutation_config.operator_swap_rate:
            op = self.mutation_operators["operator_swap"]
            mutated = op.mutate(mutated, self.rng)
            applied_operator = "operator_swap"

        # Latent interactions (exotic structures)
        elif self.rng.random() < self.mutation_config.latent_interaction_rate:
            op = self.mutation_operators["latent_interaction"]
            mutated = op.mutate(mutated, self.rng)
            applied_operator = "latent_interaction"

        # Architectural compression (sparsity-driven)
        elif self.rng.random() < self.mutation_config.compression_rate:
            op = self.mutation_operators["architectural_compression"]
            mutated = op.mutate(mutated, self.rng)
            applied_operator = "compression"

        # SINDy library mutations (basis function changes)
        elif self.rng.random() < self.mutation_config.sindy_library_mutation_rate:
            op = self.mutation_operators["sindy_library_mutation"]
            mutated = op.mutate(mutated, self.rng)
            applied_operator = "sindy_library_mutation"

        # Skip connections
        elif self.rng.random() < self.mutation_config.skip_connection_rate:
            op = self.mutation_operators["skip_connection"]
            mutated = op.mutate(mutated, self.rng)
            applied_operator = "skip_connection"

        # Operator compositions (composed functions)
        elif self.rng.random() < self.mutation_config.operator_composition_rate:
            op = self.mutation_operators["operator_composition"]
            mutated = op.mutate(mutated, self.rng)
            applied_operator = "operator_composition"

        return mutated, applied_operator

    def _extract_loss(self, metrics: Dict[str, float]) -> float:
        """Extract scalar loss value from metrics for comparison."""
        # Priority order for loss extraction
        for key in ["reconstruction_loss", "total_loss", "loss"]:
            if key in metrics:
                return float(metrics[key])
        # Fallback to average of all loss-like keys
        loss_keys = [k for k in metrics if "loss" in k.lower()]
        if loss_keys:
            return sum(float(metrics[k]) for k in loss_keys) / len(loss_keys)
        return float("inf")

    def _is_better(self, metrics: Dict[str, float]) -> bool:
        """Check if current result is better than best found so far."""
        if self.best_result is None:
            return True

        current_loss = self._extract_loss(metrics)
        best_loss = self._extract_loss(self.best_result.metrics)

        # Absolute improvement
        if current_loss < best_loss:
            return True

        # Check for relative improvement above convergence threshold
        if abs(best_loss) > 1e-6:
            relative_improvement = (best_loss - current_loss) / abs(best_loss)
            if relative_improvement > self.convergence_threshold:
                return True

        return False

    def run(
        self,
        max_evaluations: int = 100,
        track_history: bool = True,
    ) -> Iterator[SearchIterationResult]:
        """Run emergent search with dynamic mutation operators.

        Args:
            max_evaluations: Maximum number of training evaluations to perform
            track_history: Whether to track best loss history for convergence

        Yields:
            SearchIterationResult for each evaluated configuration
        """
        self.trial_count = 0
        self.results = []
        self._best_loss_history = []

        # Start with initial config
        current = self.current_config.copy()

        while self.trial_count < max_evaluations:
            self.trial_count += 1

            # Apply mutation (unless first trial)
            if self.trial_count > 1:
                current, mutation_type = self._apply_random_mutation(current)

            # Evaluate via training backend
            try:
                metrics = self.training_fn(current)
            except Exception as e:
                # Training failure - continue with next mutation
                error_config = current.copy()
                error_config["training_error"] = str(e)
                metrics = {"total_loss": float("inf"), "error": str(e)}

            # Check if better than best
            is_better = self._is_better(metrics)

            # Create result record
            result = SearchIterationResult(
                trial_id=self.trial_count,
                config=current.copy(),
                metrics=metrics,
                is_better_than_best=is_better,
                mutation_applied=mutation_type if self.trial_count > 1 else None,
            )

            # Update best tracking
            if is_better:
                self.best_result = result

                # Track convergence
                if track_history:
                    current_loss = self._extract_loss(metrics)
                    self._best_loss_history.append(current_loss)

            self.results.append(result)
            yield result

    def get_best_config(self) -> Optional[Dict[str, Any]]:
        """Get the best configuration found during search."""
        if self.best_result:
            return self.best_result.config.copy()
        return None

    def get_best_metrics(self) -> Optional[Dict[str, float]]:
        """Get metrics for the best configuration."""
        if self.best_result:
            return self.best_result.metrics.copy()
        return None

    def get_results_summary(self) -> Dict[str, Any]:
        """Get summary statistics of search results.

        Returns:
            Summary dict with counts, best values, and convergence info
        """
        if not self.results:
            return {"trials": 0}

        loss_values = [self._extract_loss(r.metrics) for r in self.results]
        non_inf_losses = [l for l in loss_values if l != float("inf")]

        # Count mutation types applied
        mutation_counts: Dict[str, int] = {}
        for result in self.results:
            if result.mutation_applied and result.mutation_applied != "none":
                mutation_counts[result.mutation_applied] = (
                    mutation_counts.get(result.mutation_applied, 0) + 1
                )

        return {
            "trials": len(self.results),
            "best_trial_id": self.best_result.trial_id if self.best_result else None,
            "best_loss": min(non_inf_losses) if non_inf_losses else float("inf"),
            "mean_loss": sum(loss_values) / len(loss_values) if loss_values else float("inf"),
            "convergence_history_length": len(self._best_loss_history),
            "mutation_counts": mutation_counts,
        }

    def get_population_stats(self) -> Dict[str, Any]:
        """Get statistics about the searched configurations.

        Returns:
            Stats dict with configuration diversity metrics
        """
        if not self.results:
            return {}

        # Extract feature dimensions from architectures
        widths_variations = []
        latent_dims = []
        poly_orders = []
        has_latent_interactions = 0

        for result in self.results:
            config = result.config

            # Track width variations
            if "ae_widths_0" in config:
                widths_variations.append(len(config["ae_widths_0"]))

            # Track latent dimensions
            if "latent_dim" in config:
                latent_dims.append(config["latent_dim"])

            # Track polynomial order
            if "poly_order" in config:
                poly_orders.append(config["poly_order"])

            # Track emergent features
            if config.get("latent_interactions"):
                has_latent_interactions += 1

        return {
            "avg_hidden_layers": sum(widths_variations) / len(widths_variations)
            if widths_variations
            else 0,
            "latent_dim_range": [min(latent_dims), max(latent_dims)]
            if latent_dims
            else None,
            "poly_order_range": [min(poly_orders), max(poly_orders)]
            if poly_orders
            else None,
            "emergent_arch_count": has_latent_interactions,
        }


def create_emergent_agent(
    initial_config: Dict[str, Any],
    training_fn: Callable[[Dict[str, Any]], Dict[str, float]],
    seed: Optional[int] = None,
) -> EmergentSearchAgent:
    """Factory function to create an emergent search agent.

    Args:
        initial_config: Starting hyperparameter configuration
        training_fn: Training evaluation function
        seed: Random seed for reproducibility

    Returns:
        Configured EmergentSearchAgent instance
    """
    return EmergentSearchAgent(
        initial_config=initial_config,
        training_fn=training_fn,
        seed=seed,
    )


class EmergentEvolutionaryAgent(EmergentSearchAgent):
    """Evolutionary variant of emergent search with population-based search.

    This agent maintains a population of configurations and applies:
    - Selection (tournament selection)
    - Crossover (swap width configurations between parents)
    - Mutation (emergent operators as above)
    """

    def __init__(
        self,
        initial_pop_size: int = 10,
        training_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        seed: Optional[int] = None,
    ):
        """Initialize evolutionary emergent agent.

        Args:
            initial_pop_size: Initial population size
            training_fn: Training evaluation function
            seed: Random seed for reproducibility
        """
        self.training_fn = training_fn
        self.rng = random.Random(seed) if seed else random.Random()
        self.results: List[SearchIterationResult] = []

        # Initialize empty population (will be filled during run)
        self.population: List[Dict[str, Any]] = []
        self.pop_metrics: List[Dict[str, float]] = []

    def _tournament_selection(self, k: int = 3) -> Dict[str, Any]:
        """Tournament selection from population.

        Args:
            k: Number of candidates to consider in tournament

        Returns:
            Selected configuration (best of k random samples)
        """
        candidates = self.rng.sample(
            list(enumerate(self.pop_metrics)), k=min(k, len(self.pop_metrics))
        )
        # Select best (lowest loss) from tournament
        selected = min(candidates, key=lambda x: self._extract_loss(x[1]))
        return self.population[selected[0]]

    def _crossover(self, parent1: Dict[str, Any], parent2: Dict[str, Any]) -> Dict[str, Any]:
        """Single-point crossover for width configurations.

        Args:
            parent1: First parent configuration
            parent2: Second parent configuration

        Returns:
            Child configuration with mixed features from both parents
        """
        child = {}

        # Crossover width configurations
        if "ae_widths_0" in parent1 and "ae_widths_0" in parent2:
            point = self.rng.randint(1, min(len(parent1["ae_widths_0"]), len(parent2["ae_widths_0"])) - 1)
            child["ae_widths_0"] = parent1["ae_widths_0"][:point] + parent2["ae_widths_0"][point:]
        else:
            child["ae_widths_0"] = parent1.get("ae_widths_0", [64, 32])

        # Mix other hyperparameters (50% chance for each)
        common_params = ["latent_dim", "poly_order", "activation"]
        for param in common_params:
            if param in parent1 or param in parent2:
                child[param] = self.rng.choice([parent1.get(param), parent2.get(param)])

        # Inherit emergent flags from one parent
        emergent_flags = ["latent_multiplicative", "latent_gated", "sindy_coupled_terms"]
        for flag in emergent_flags:
            if flag in parent1 or flag in parent2:
                child[flag] = self.rng.choice([parent1.get(flag), parent2.get(flag)])

        return child

    def _crossover_parents(
        self, config1: Dict[str, Any], config2: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Create children via crossover of two parents.

        Args:
            config1: First parent configuration
            config2: Second parent configuration

        Returns:
            List of child configurations (usually 2)
        """
        child1 = self._crossover(config1, config2)
        child2 = self._crossover(config2, config1)
        return [child1, child2]

    def run_evolutionary_search(
        self,
        generations: int = 50,
        pop_size: int = 20,
        mutation_rate: float = 0.3,
    ) -> Iterator[SearchIterationResult]:
        """Run evolutionary search with emergent mutations.

        Args:
            generations: Number of generations to evolve
            pop_size: Population size (max individuals)
            mutation_rate: Probability of mutation per individual per generation

        Yields:
            SearchIterationResult for each evaluated configuration
        """
        # Initialize population with random configs
        self.population = [self.initial_config.copy() for _ in range(pop_size)]
        self.trial_count = 0

        # Evaluate initial population
        for config in self.population:
            metrics = self.training_fn(config)
            self.pop_metrics.append(metrics)
            result = SearchIterationResult(
                trial_id=self._increment_trial(),
                config=config.copy(),
                metrics=metrics,
                is_better_than_best=False,  # Will update after all evals
            )
            self.results.append(result)
            yield result

        # Evolutionary loop
        for generation in range(generations):
            new_population = []
            new_metrics = []

            # Elitism: keep best individual
            best_idx = min(
                range(len(self.pop_metrics)), key=lambda i: self._extract_loss(self.pop_metrics[i])
            )
            new_population.append(self.population[best_idx].copy())
            new_metrics.append(self.pop_metrics[best_idx].copy())

            # Generate rest of population via selection, crossover, mutation
            while len(new_population) < pop_size:
                parent1 = self._tournament_selection()
                parent2 = self._tournament_selection()

                # Crossover
                children = self._crossover_parents(parent1, parent2)

                for child in children:
                    if len(new_population) >= pop_size:
                        break

                    # Mutation with emergent operators
                    if self.rng.random() < mutation_rate:
                        child, _ = self._apply_random_mutation(child)

                    # Evaluate child
                    try:
                        metrics = self.training_fn(child)
                        result = SearchIterationResult(
                            trial_id=self._increment_trial(),
                            config=child.copy(),
                            metrics=metrics,
                            is_better_than_best=False,
                            mutation_applied="mutation",
                        )
                        new_population.append(child.copy())
                        new_metrics.append(metrics)
                        self.results.append(result)
                        yield result
                    except Exception:
                        continue

            # Replace population
            self.population = new_population
            self.pop_metrics = new_metrics

            # Update best from current generation
            gen_best_idx = min(
                range(len(new_metrics)), key=lambda i: self._extract_loss(new_metrics[i])
            )
            gen_best_metrics = new_metrics[gen_best_idx]

            if not self.best_result or self._extract_loss(gen_best_metrics) < self._extract_loss(
                self.best_result.metrics
            ):
                self.best_result = SearchIterationResult(
                    trial_id=self.results[-1].trial_id,
                    config=new_population[gen_best_idx].copy(),
                    metrics=gen_best_metrics.copy(),
                    is_better_than_best=True,
                )

    def _increment_trial(self) -> int:
        """Increment and return trial counter."""
        self.trial_count += 1
        return self.trial_count
