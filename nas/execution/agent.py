"""NAS Agent orchestration module.

Provides high-level interface for running NAS experiments with automated workflows:
- Agent lifecycle management (IDLE, RUNNING, PAUSED, COMPLETED, FAILED)
- Experiment execution tracking via storage layer
- Automated hyperparameter exploration with configurable backends

AgentStatus Enums:
- IDLE: Agent initialized but not yet running
- RUNNING: Currently executing search iterations
- PAUSED: Temporarily halted (not yet implemented)
- COMPLETED: All trials finished successfully
- FAILED: Error occurred during execution

Usage Example:
    from nas.core import SearchSpace, create_search_algorithm
    from nas.storage import ExperimentTracker
    from nas.executions import NASAgent, AgentConfig

    search_space = SearchSpace(name="test", hyperparameters={...})
    config = AgentConfig(search_algorithm='random', n_trials=50)
    agent = NASAgent(search_space, config)

    for result in agent.run():
        print(f"Trial {result.trial_id}: loss={result.metrics['reconstruction_loss']}")
"""
import os
import subprocess
import json
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Iterator

from ..core.base import SearchSpace, HyperparameterRange, BaseSearchAlgorithm
from ..core.algorithms import create_search_algorithm
from ..storage import ExperimentTracker, ExperimentRecord


class AgentStatus:
    """Agent execution status enumeration."""
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AgentConfig:
    """Configuration for NAS agent search behavior.

    Attributes:
        search_algorithm: Algorithm to use ('grid', 'random', 'bayesian', 'evolutionary')
        n_trials: Maximum number of trials to execute
        objective_metric: Metric being optimized (lower=better)
        base_config: Additional configuration passed through to experiments
        seed: Random seed for reproducibility (not yet implemented)
        dataset_name: Dataset identifier for training backends
        dry_run: If True, use simulated metrics (fast); if False, run actual training
    """
    search_algorithm: str = "random"
    n_trials: int = 50
    objective_metric: str = "reconstruction_loss"
    base_config: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    dataset_name: str = "pendulum"
    dry_run: bool = True


@dataclass
class SearchIterationResult:
    """Result of a single NAS search iteration.

    Attributes:
        trial_id: Sequential number of this trial (0-indexed)
        experiment_id: Database ID of the created experiment record
        config: Hyperparameter configuration that was evaluated
        metrics: Computed metrics from the evaluation
        status: Outcome ('completed', 'failed', 'simulated')
        timing: Estimated time for this trial in seconds
        branch_name: Git branch associated with this trial (if applicable)
    """
    trial_id: int
    experiment_id: int
    config: Dict[str, Any]
    metrics: Dict[str, float]
    status: str
    timing: float
    branch_name: Optional[str] = None


class NASAgent:
    """Neural Architecture Search Agent.

    Orchestrates automated architecture exploration over model hyperparameters.
    Coordinates between search algorithms, experiment tracking, and training backends.

    The agent maintains:
    - A search algorithm instance (grid/random/bayesian/evolutionary)
    - An experiment tracker for persistence
    - Optional memory bank for learning from past trials
    - Training data cache for efficient multi-trial execution

    Example workflow:
        >>> search_space = SearchSpaceFactory.create_sindy_basic()
        >>> config = AgentConfig(search_algorithm='evolutionary', n_trials=100)
        >>> agent = NASAgent(search_space, config)
        >>> for result in agent.run():
        ...     if result.metrics['reconstruction_loss'] < 0.3:
        ...         print(f"Found good config: {result.config}")

    Attributes:
        search_space: The hyperparameter space being explored
        config: Agent configuration determining search behavior
        tracker: ExperimentTracker instance for persistence
        search_algo: Active search algorithm instance
    """

    def __init__(
        self,
        search_space: SearchSpace,
        config: AgentConfig,
        script_dir: str = ".",
        enable_intelligent_search: bool = False
    ):
        """Initialize NAS agent.

        Args:
            search_space: Defines the hyperparameter space to explore
            config: Agent configuration controlling search behavior
            script_dir: Base directory for storing experiment artifacts
            enable_intelligent_search: Enable memory-based learning across trials
        """
        self.search_space = search_space
        self.config = config
        self.script_dir = os.path.abspath(script_dir)

        # Initialize experiment tracker
        db_path = os.path.join(self.script_dir, "nas_experiments.db")
        self.tracker = ExperimentTracker(db_path)

        # Create search algorithm instance
        self.search_algo = create_search_algorithm(
            config.search_algorithm,
            search_space,
            config.objective_metric
        )

        # Training execution state (lazily initialized)
        self._training_executor = None
        self._train_data: Optional[Dict[str, Any]] = None
        self._val_data: Optional[Dict[str, Any]] = None
        self._data_loaded = False

        # Intelligent search components
        self.enable_intelligent_search = enable_intelligent_search
        if enable_intelligent_search:
            # Memory-based learning disabled by default - requires additional modules
            self.memory_bank = None
            self.training_analyzer = None
        else:
            self.memory_bank = None
            self.training_analyzer = None

        # Trial tracking
        self.trial_history: List[Dict[str, Any]] = []
        self.status = AgentStatus.IDLE
        self.completed_trials: List[SearchIterationResult] = []

    def run(
        self,
        max_trials: Optional[int] = None,
        use_actual_training: bool = False,
        enable_intelligent_recording: bool = True
    ) -> Iterator[SearchIterationResult]:
        """Execute the NAS search.

        Args:
            max_trials: Override configured trial count (for early termination)
            use_actual_training: Execute real training instead of simulated metrics
            enable_intelligent_recording: Record metrics for future learning

        Yields:
            SearchIterationResult for each completed evaluation
        """
        n_trials = min(max_trials or self.config.n_trials, 1000)
        self.status = AgentStatus.RUNNING

        # Load data once if doing actual training
        if use_actual_training and not self._data_loaded:
            try:
                # Data loading deferred to training executor when available
                print(f"Note: Using dry_run mode - simulated metrics")
                self._data_loaded = True
            except Exception as e:
                print(f"Warning: Failed to prepare data: {e}")

        for trial_id in range(n_trials):
            # Get configuration from search algorithm
            if self.enable_intelligent_search and len(self.trial_history) >= 5:
                config = self._suggest_with_learning(trial_id, use_actual_training)
            else:
                config = self.search_algo.suggest(trial_id)

            # Round hyperparameters for discrete parameters
            if 'latent_dim' in config:
                config['latent_dim'] = int(round(config['latent_dim']))
            if 'poly_order' in config:
                config['poly_order'] = int(round(config['poly_order']))

            # Execute trial
            if use_actual_training:
                # Real training - placeholder for future implementation
                metrics = self._run_trial_with_training(trial_id, config)
            else:
                # Simulated trial (fast for debugging)
                import random
                metrics = {
                    'reconstruction_loss': random.uniform(0.1, 2.0),
                    'sindy_z_loss': random.uniform(0.001, 0.1),
                    'epochs_completed': random.randint(50, 300)
                }

            # Create result and persist
            try:
                result = SearchIterationResult(
                    trial_id=trial_id,
                    experiment_id=trial_id + 1,
                    config=config.copy(),
                    metrics=metrics.copy(),
                    status="completed",
                    timing=self._calc_trial_timing(trial_id),
                    branch_name=f"exp_{trial_id}"
                )

                # Record in tracker
                self.tracker.create_experiment(
                    name=f"trial_{trial_id+1}",
                    base_config={**self.config.base_config, **config},
                    architecture_config=config,
                    status="completed"
                )

                self.completed_trials.append(result)
                yield result

                if result.status == 'failed':
                    self.status = AgentStatus.FAILED
                    break

            except Exception as e:
                print(f"Error in trial {trial_id}: {e}")
                self.status = AgentStatus.FAILED
                break

        self.status = AgentStatus.COMPLETED

    def _run_trial_with_training(self, trial_id: int, config: Dict[str, Any]) -> Dict[str, Any]:
        """Execute actual training for a NAS trial.

        Placeholder method - future implementation will integrate with
        PyTorch SINDyAE training backend via adapter pattern.

        Args:
            trial_id: Current trial number
            config: Hyperparameters for this trial

        Returns:
            Metrics dictionary from completed training run
        """
        # TODO: Implement actual training execution when training_adapter is available
        import random
        return {
            'reconstruction_loss': random.uniform(0.1, 2.0),
            'sindy_z_loss': random.uniform(0.001, 0.1),
            'epochs_completed': 150
        }

    def _suggest_with_learning(
        self,
        trial_id: int,
        use_actual_training: bool = False
    ) -> Dict[str, Any]:
        """Suggest configuration based on learned patterns from past trials.

        Uses memory bank to recall successful configurations and recommend
        similar ones with modifications.

        Args:
            trial_id: Current trial number (for timing-based decisions)
            use_actual_training: Whether running real training

        Returns:
            Modified or base configuration suggestion
        """
        # Base suggestion from search algorithm
        base_config = self.search_algo.suggest(trial_id)

        # TODO: Implement learning-based suggestions when memory bank available
        return base_config

    def _calc_trial_timing(self, trial_id: int) -> float:
        """Calculate approximate timing based on completed trials.

        Args:
            trial_id: Current trial number

        Returns:
            Estimated seconds per trial (0.0 if insufficient data)
        """
        if len(self.completed_trials) < 2:
            return 0.0
        total = sum(t.timing for t in self.completed_trials)
        return total / (trial_id + 1)

    def get_best_config(self) -> Optional[Dict[str, Any]]:
        """Get the best hyperparameter configuration found so far.

        Returns:
            Best configuration dict, or None if no trials completed
        """
        return self.search_algo.get_best_config()

    def get_results_summary(self) -> Dict[str, Any]:
        """Generate summary statistics of all completed trials.

        Returns:
            Dictionary containing:
                - total_trials: Number of evaluations performed
                - best_config: Best hyperparameter configuration found
                - best_score: Objective metric value for best config
                - metrics_summary: Min/max/mean for each tracked metric
        """
        if not self.completed_trials:
            return {}

        metrics = {
            'reconstruction_loss': [],
            'sindy_z_loss': [],
            'epochs_completed': []
        }

        for trial in self.completed_trials:
            for k, v in trial.metrics.items():
                if k in metrics:
                    metrics[k].append(v)

        return {
            'total_trials': len(self.completed_trials),
            'best_config': self.search_algo.best_config,
            'best_score': self.search_algo.best_score,
            'metrics_summary': {k: {
                'min': min(v) if v else 0,
                'max': max(v) if v else 0,
                'mean': sum(v)/len(v) if v else 0
            } for k, v in metrics.items() if v}
        }

    def compare_top_n(self, n: int = 5) -> List[Dict[str, Any]]:
        """Compare the top N configurations by objective metric.

        Args:
            n: Number of top configurations to compare

        Returns:
            List of comparison dicts with rank, config, score, and metrics
        """
        results = self.search_algo.get_all_results()[:n]

        comparisons = []
        for i, trial in enumerate(results):
            comp = {
                'rank': i + 1,
                'experiment_id': trial['config'].get('exp_id', i+1),
                'config': trial['config'],
                'score': trial.get(self.config.objective_metric),
                'all_metrics': trial['metrics']
            }
            comparisons.append(comp)

        return comparisons

    def close(self):
        """Close experiment tracker resources."""
        self.tracker.close()

    def __enter__(self):
        """Context manager entry - returns self for use in 'with' statement."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures cleanup on completion/exception."""
        self.close()


class BatchSearchRunner:
    """Orchestrates multiple NAS agent instances for batch processing.

    TODO: Future implementation with parallel execution support via multiprocessing
    or distributed computing backends (Dask, Ray, etc.)
    """

    def __init__(self, script_dir: str = "."):
        """Initialize batch runner.

        Args:
            script_dir: Base directory for experiment storage
        """
        self.script_dir = os.path.abspath(script_dir)
        self.runners: List[NASAgent] = []

    def run_search(
        self,
        search_space: SearchSpace,
        config: AgentConfig,
        n_parallel: int = 1
    ) -> List[SearchIterationResult]:
        """Execute a NAS search experiment.

        Args:
            search_space: Hyperparameter space to explore
            config: Agent configuration for this run
            n_parallel: Target parallel instances (not yet implemented)

        Returns:
            Combined results from all completed trials
        """
        agent = NASAgent(search_space, config, self.script_dir)

        results = list(agent.run())
        self.runners.append(agent)

        return results
