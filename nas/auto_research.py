"""Auto-research loop for Neural Architecture Search.

Provides a comprehensive framework for automated architecture exploration with:
- Multiple search strategies (random, grid, Bayesian, evolutionary)
- Systematic hyperparameter sweeps
- Multi-objective optimization (accuracy vs sparsity)
- Intelligent adaptive search based on early results
- Performance monitoring and progress tracking
"""
import os
import time
import json
import warnings
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Callable, Tuple
from datetime import datetime
from enum import Enum

import numpy as np

from .agent import NASAgent, AgentConfig, SearchIterationResult
from .search_algorithms import (
    SearchSpace, HyperparameterRange,
    BaseSearchAlgorithm, GridSearch, RandomSearch,
    BayesianOptimization, EvolutionarySearch,
    SINDySpecificSearch, create_search_algorithm,
    SearchSpaceFactory
)
from .experiment_tracker import ExperimentTracker


class ResearchPhase(Enum):
    """Phases of the auto-research process."""
    INITIALIZATION = "initialization"
    RANDOM_EXPLORATION = "random_exploration"  # Initial random sampling
    ADAPTIVE_SEARCH = "adaptive_search"  # Bayesian/evolutionary based on results
    FINE_TUNING = "fine_tuning"  # Local search around best configs


@dataclass
class ResearchProgress:
    """Tracks progress of the research loop."""
    phase: ResearchPhase = ResearchPhase.INITIALIZATION
    total_trials: int = 0
    completed_trials: int = 0
    current_best_loss: float = float('inf')
    best_config: Optional[Dict[str, Any]] = None
    start_time: Optional[datetime] = None
    elapsed_time: float = 0.0

    def to_dict(self) -> dict:
        return {
            'phase': self.phase.value,
            'total_trials': self.total_trials,
            'completed_trials': self.completed_trials,
            'current_best_loss': self.current_best_loss,
            'best_config': self.best_config,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'elapsed_time': self.elapsed_time
        }


@dataclass
class ResearchConfig:
    """Configuration for the auto-research loop."""

    # Search parameters
    n_trials: int = 50
    search_algorithm: str = "bayesian"  # random, grid, bayesian, evolutionary, sindy_specific
    objective_metric: str = "reconstruction_loss"

    # Phase configuration
    random_exploration_trials: int = 10  # Initial random sampling
    adaptive_threshold: int = 15  # Switch to adaptive search after this many trials

    # Search space
    search_space_type: str = "sindy_basic"  # sindy_basic, sindy_full, classification_sindy

    # Dataset configuration
    dataset_name: str = "pendulum"
    batch_size: int = 64
    epochs_per_trial: int = 100

    # Multi-objective settings
    sparsity_weight: float = 0.3  # Weight for sparsity in multi-objective score
    target_sparsity: float = 0.7  # Target sparsity ratio

    # Performance monitoring
    progress_callback: Optional[Callable[[ResearchProgress], None]] = None
    trial_callback: Optional[Callable[[int, Dict[str, Any], Dict[str, float]], None]] = None

    # Output settings
    output_dir: str = "nas_research_results"
    save_checkpoints: bool = True
    checkpoint_interval: int = 10  # Save progress every N trials

    # Adaptive search parameters
    early_stopping_patience: int = 5  # Trials without improvement before adapting


class AutoResearchLoop:
    """Automated research loop for SINDy architecture exploration.

    This class orchestrates systematic architecture search with multiple phases:
    1. Random exploration - Initial broad sampling
    2. Adaptive search - Bayesian/evolutionary based on collected results
    3. Fine-tuning - Local optimization around promising configs

    Example usage:
        config = ResearchConfig(n_trials=50, dataset_name="pendulum")
        loop = AutoResearchLoop(config)

        for progress in loop.run():
            print(f"Trial {progress.completed_trials}: best_loss={progress.current_best_loss:.4f}")

        print("\nBest configuration:", loop.get_best_config())
    """

    def __init__(self, config: ResearchConfig):
        self.config = config
        self.tracker = ExperimentTracker(
            os.path.join("nas", "nas_experiments.db")
        )

        # Initialize search space and algorithm
        self.search_space = SearchSpaceFactory.create_search_space(
            config.search_space_type
        )
        self.search_algorithm: Optional[BaseSearchAlgorithm] = None

        # Progress tracking
        self.progress = ResearchProgress()
        self.all_results: List[Dict[str, Any]] = []

        # Timing for adaptive switching
        self.last_adaptation_check = 0
        self.trials_without_improvement = 0
        self.best_scores_history: List[float] = []

    def _create_search_algorithm(self) -> BaseSearchAlgorithm:
        """Create the appropriate search algorithm."""
        return create_search_algorithm(
            algorithm_type=self.config.search_algorithm,
            search_space=self.search_space,
            objective_metric=self.config.objective_metric,
            n_init=self.config.random_exploration_trials
        )

    def _determine_phase(self) -> ResearchPhase:
        """Determine current research phase based on progress."""
        if self.progress.completed_trials == 0:
            return ResearchPhase.INITIALIZATION

        completed = self.progress.completed_trials

        # Phase 1: Random exploration (initial trials)
        if completed <= self.config.random_exploration_trials:
            return ResearchPhase.RANDOM_EXPLORATION

        # Phase 2: Adaptive search (Bayesian/evolutionary)
        if completed < self.config.adaptive_threshold:
            return ResearchPhase.ADAPTIVE_SEARCH

        # Phase 3: Fine-tuning around best config
        if self.progress.current_best_loss < float('inf'):
            return ResearchPhase.FINE_TUNING

        return ResearchPhase.ADAPTIVE_SEARCH

    def _switch_search_algorithm(self):
        """Switch to a more sophisticated algorithm based on results."""
        # Use Bayesian optimization or evolutionary search after initial exploration
        if self.config.search_algorithm in ["bayesian", "sindy_specific"]:
            new_algo = BayesianOptimization(
                search_space=self.search_space,
                objective_metric=self.config.objective_metric,
                n_init=min(self.config.random_exploration_trials, max(5, self.progress.completed_trials // 2))
            )
        elif self.config.search_algorithm == "evolutionary":
            new_algo = EvolutionarySearch(
                search_space=self.search_space,
                objective_metric=self.config.objective_metric,
                population_size=30,
                mutation_rate=0.3
            )
        else:
            return

        # Transfer existing results to new algorithm
        for result in self.all_results:
            new_algo.record_result(result['config'], result['metrics'])

        self.search_algorithm = new_algo

    def _compute_multi_objective_score(self, metrics: Dict[str, float]) -> float:
        """Compute multi-objective score balancing accuracy and sparsity.

        Score = recon_loss + lambda * (sparsity_target - sparsity_ratio)^2
        Lower is better, penalizes deviating from target sparsity.
        """
        recon_loss = metrics.get('reconstruction_loss', float('inf'))

        # Estimate sparsity from L1 norm and active coefficients if available
        l1_norm = metrics.get('l1_coefficients', 0)
        active_coeffs = metrics.get('active_coefficients', 0)
        total_coeffs = metrics.get('total_coefficients', 1)

        if active_coeffs > 0:
            sparsity_ratio = 1 - (active_coeffs / total_coeffs)
        else:
            # Estimate from L1 norm if we have it
            sparsity_ratio = max(0.1, min(0.9, l1_norm / 100))

        # Penalty for deviating from target sparsity
        sparsity_penalty = self.config.sparsity_weight * (
            self.config.target_sparsity - sparsity_ratio
        ) ** 2

        return recon_loss + sparsity_penalty

    def _update_progress(self, trial_id: int, config: Dict[str, Any], metrics: Dict[str, float]):
        """Update research progress tracking."""
        self.progress.completed_trials += 1
        self.progress.elapsed_time = time.time() - (
            self.progress.start_time.timestamp() if self.progress.start_time else time.time()
        )

        score = self._compute_multi_objective_score(metrics)
        self.best_scores_history.append(score)

        # Check for improvement
        best_recon = metrics.get('reconstruction_loss', float('inf'))
        if best_recon < self.progress.current_best_loss:
            self.progress.current_best_loss = best_recon
            self.progress.best_config = config.copy()
            self.trials_without_improvement = 0

            # Update search algorithm with new best
            if self.search_algorithm:
                self.search_algorithm.record_result(config, metrics)
        else:
            self.trials_without_improvement += 1

        # Record result
        self.all_results.append({
            'trial_id': trial_id,
            'config': config,
            'metrics': metrics,
            'score': score
        })

        # Phase transition check
        if (self.progress.completed_trials > self.config.random_exploration_trials and
                self.search_algorithm is None):
            self._switch_search_algorithm()

        # Progress callback
        if self.config.progress_callback:
            self.config.progress_callback(self.progress)

        # Trial callback
        if self.config.trial_callback:
            try:
                self.config.trial_callback(trial_id, config, metrics)
            except Exception as e:
                print(f"Trial callback error: {e}")

        # Checkpoint save
        if (self.config.save_checkpoints and
                self.progress.completed_trials % self.config.checkpoint_interval == 0):
            self._save_checkpoint()

    def _save_checkpoint(self):
        """Save research progress checkpoint."""
        checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(
            checkpoint_dir,
            f"checkpoint_trial_{self.progress.completed_trials}.json"
        )

        checkpoint_data = {
            'timestamp': datetime.now().isoformat(),
            'progress': self.progress.to_dict(),
            'all_results': self.all_results,
            'search_space': {
                'name': self.search_space.name,
                'hyperparameters': {
                    k: {
                        'min_val': v.min_val,
                        'max_val': v.max_val,
                        'values': v.values
                    } for k, v in self.search_space.hyperparameters.items()
                }
            },
            'config_dict': {
                'n_trials': self.config.n_trials,
                'search_algorithm': self.config.search_algorithm,
                'objective_metric': self.config.objective_metric,
                'dataset_name': self.config.dataset_name
            }
        }

        with open(checkpoint_path, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)

    def _load_checkpoint(self) -> Optional[str]:
        """Load the most recent checkpoint if exists."""
        checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        if not os.path.exists(checkpoint_dir):
            return None

        checkpoints = sorted([
            f for f in os.listdir(checkpoint_dir)
            if f.startswith("checkpoint_trial_") and f.endswith(".json")
        ])

        if not checkpoints:
            return None

        checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])
        with open(checkpoint_path, 'r') as f:
            checkpoint_data = json.load(f)

        # Restore state
        self.all_results = checkpoint_data['all_results']
        self.progress.completed_trials = checkpoint_data['progress']['completed_trials']
        self.progress.current_best_loss = checkpoint_data['progress']['current_best_loss']
        self.progress.best_config = checkpoint_data['progress']['best_config']
        self.best_scores_history = [r['score'] for r in self.all_results]

        return checkpoint_path

    def run(self, resume_from_checkpoint: bool = False) -> None:
        """Execute the auto-research loop.

        Args:
            resume_from_checkpoint: If True, resume from most recent checkpoint
        """
        # Load checkpoint if available
        if resume_from_checkpoint:
            loaded_path = self._load_checkpoint()
            if loaded_path:
                print(f"Resumed from checkpoint: {loaded_path}")
            else:
                print("No checkpoint found, starting fresh")

        self.progress.start_time = datetime.now()
        print("\n" + "=" * 60)
        print("AUTO-RESEARCH LOOP STARTED")
        print("=" * 60)
        print(f"Search Space: {self.search_space.name}")
        print(f"Algorithm: {self.config.search_algorithm}")
        print(f"Total Trials: {self.config.n_trials}")
        print(f"Dataset: {self.config.dataset_name}")
        print("=" * 60 + "\n")

        # Initialize agent for actual training trials
        agent_config = AgentConfig(
            search_algorithm=self.config.search_algorithm,
            n_trials=self.config.n_trials,
            objective_metric=self.config.objective_metric,
            dataset_name=self.config.dataset_name,
            dry_run=False  # Use actual training
        )

        self.agent = NASAgent(self.search_space, agent_config)

        for result in self.agent.run(max_trials=self.config.n_trials):
            trial_id = result.trial_id
            config = result.config
            metrics = result.metrics

            # Update progress tracking
            self._update_progress(trial_id, config, metrics)

            # Print progress
            if (trial_id + 1) % 5 == 0 or trial_id == 0:
                print(f"Trial {trial_id + 1}/{self.config.n_trials}: "
                      f"recon_loss={metrics.get('reconstruction_loss', 0):.4f}, "
                      f"sindy_z={metrics.get('sindy_z_loss', 0):.4f}")

        # Final summary
        self._print_final_summary()

    def _print_final_summary(self):
        """Print final research summary."""
        print("\n" + "=" * 60)
        print("RESEARCH SUMMARY")
        print("=" * 60)

        if self.progress.best_config:
            print(f"\nBest Configuration:")
            for k, v in self.progress.best_config.items():
                print(f"  {k}: {v}")

            print(f"\nBest Metrics:")
            best_trial = max(self.all_results, key=lambda x: x['score'])
            for k, v in best_trial['metrics'].items():
                if isinstance(v, float):
                    print(f"  {k}: {v:.6f}")

        print(f"\nSearch Statistics:")
        print(f"  Total trials: {len(self.all_results)}")
        print(f"  Phase transitioned to: {self._determine_phase().value}")

        # Top 5 configurations by score
        sorted_results = sorted(
            self.all_results,
            key=lambda x: x['score']
        )[:5]

        if sorted_results:
            print(f"\nTop 5 Configurations:")
            for i, result in enumerate(sorted_results, 1):
                config_str = json.dumps({
                    k: v for k, v in result['config'].items()
                    if k in ['latent_dim', 'poly_order']
                })
                print(f"  {i}. Score: {result['score']:.4f} | {config_str}")

        print("=" * 60 + "\n")


def create_search_space_from_config(space_type: str = "sindy_basic") -> SearchSpace:
    """Utility function to create search space from string type."""
    factories = {
        "sindy_basic": SearchSpaceFactory.create_sindy_basic,
        "sindy_full": SearchSpaceFactory.create_sindy_full,
        "classification_sindy": SearchSpaceFactory.create_classification_sindy,
    }

    if space_type not in factories:
        raise ValueError(
            f"Unknown search space type: {space_type}. "
            f"Choose from: {list(factories.keys())}"
        )

    return factories[space_type]()


# Run as script for quick testing
if __name__ == "__main__":
    # Simple test run with random search
    print("Running quick NAS auto-research loop...\n")

    config = ResearchConfig(
        n_trials=5,  # Small number for demo
        search_algorithm="random",
        dataset_name="pendulum",
        output_dir="nas_research_results"
    )

    loop = AutoResearchLoop(config)
    loop.run()
