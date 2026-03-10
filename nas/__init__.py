"""Neural Architecture Search for SINDy Model Discovery.

Automated exploration of SINDy autoencoder architectures with:
- Multiple search algorithms (grid, random, bayesian, evolutionary)
- SQLite-based experiment tracking
- Git branch per experiment for reproducibility
- Pareto-optimal configuration identification
- Emergent architecture search with layer birth/death and operator mutations

MODULAR STRUCTURE:
The NAS module has been refactored into a modular structure:

    nas.core.*      - Pure search algorithms (no external deps)
    nas.spaces.*    - Standardized search space definitions
    nas.storage.*   - SQLite experiment tracking
    nas.adapters.*  - Adapter pattern for training backends
    nas.execution.* - High-level agent orchestration

Backward-compatible imports from root still work.
"""

# === Backward Compatibility Layer (deprecated but supported) ===

from .search_algorithms import (
    SearchSpace, HyperparameterRange, BaseSearchAlgorithm,
    GridSearch, RandomSearch, BayesianOptimization,
    EvolutionarySearch, SINDySpecificSearch,
    create_search_algorithm, SearchSpaceFactory,
)
from .experiment_tracker import ExperimentTracker, ExperimentRecord
from .agent import NASAgent, AgentConfig, SearchIterationResult
from .git_utils import GitWorkflow
from .comparison import ArchitectureComparator, MetricsDashboard
from .emergent_search import (
    EmergentSearchAgent,
    EmergentMutationConfig,
    create_emergent_agent,
    EmergentLayerBirth,
    EmergentLayerDeath,
    EmergentOperatorSwap,
    EmergentLatentInteraction,
    EmergentArchitecturalCompression,
    EmergentSINDyLibraryMutation,
    EmergentSkipConnection,
    EmergentOperatorLibrarySearch,
)

# === New Modular Structure Exports (recommended for new code) ===

from nas.core import (
    HyperparameterRange as CoreHyperparameterRange,
    SearchSpace as CoreSearchSpace,
    BaseSearchAlgorithm as CoreBaseSearchAlgorithm,
    GridSearch as CoreGridSearch,
    RandomSearch as CoreRandomSearch,
    BayesianOptimization as CoreBayesianOptimization,
    EvolutionarySearch as CoreEvolutionarySearch,
    SINDySpecificSearch as CoreSINDySpecificSearch,
    create_search_algorithm as core_create_search_algorithm,
)

from nas.spaces import SINDySearchSpaces, SearchSpaceFactory

from nas.storage import ExperimentTracker as StorageExperimentTracker, ExperimentRecord as StorageExperimentRecord

from nas.execution import NASAgent as ExecutionNASAgent, AgentConfig as ExecutionAgentConfig

from nas.adapters.sindy import (
    SINDyModelAdapter,
    SINDyTrainerAdapter,
    ModelConfig,
    PyTorchSINDyModelAdapter,
    PyTorchSINDyTrainerAdapter,
)

__all__ = [
    # Backward-compatible exports (deprecated but supported)
    'ExperimentTracker',
    'ExperimentRecord',
    'SearchSpace',
    'HyperparameterRange',
    'BaseSearchAlgorithm',
    'GridSearch',
    'RandomSearch',
    'BayesianOptimization',
    'EvolutionarySearch',
    'SINDySpecificSearch',
    'create_search_algorithm',
    'NASAgent',
    'AgentConfig',
    'SearchIterationResult',
    'SearchSpaceFactory',
    'GitWorkflow',
    'ArchitectureComparator',
    'MetricsDashboard',
    'EmergentSearchAgent',
    'EmergentMutationConfig',
    'create_emergent_agent',
    'EmergentLayerBirth',
    'EmergentLayerDeath',
    'EmergentOperatorSwap',
    'EmergentLatentInteraction',
    'EmergentArchitecturalCompression',
    'EmergentSINDyLibraryMutation',
    'EmergentSkipConnection',
    'EmergentOperatorLibrarySearch',

    # New modular exports (recommended)
    'CoreHyperparameterRange',
    'CoreSearchSpace',
    'CoreBaseSearchAlgorithm',
    'CoreGridSearch',
    'CoreRandomSearch',
    'CoreBayesianOptimization',
    'CoreEvolutionarySearch',
    'CoreSINDySpecificSearch',
    'core_create_search_algorithm',
    'SINDySearchSpaces',
    'StorageExperimentTracker',
    'StorageExperimentRecord',
    'ExecutionNASAgent',
    'ExecutionAgentConfig',
    'SINDyModelAdapter',
    'SINDyTrainerAdapter',
    'ModelConfig',
    'PyTorchSINDyModelAdapter',
    'PyTorchSINDyTrainerAdapter',
]
