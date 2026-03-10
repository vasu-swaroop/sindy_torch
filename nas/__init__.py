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
    nas.workflow.*  - Git workflow utilities
    nas.analysis.*  - Comparison and dashboard tools
    nas.emergent.*  - Emergent architecture operators
    nas.literature.*- Paper search and orthogonal exploration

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
from .paper_referral import (
    PaperMetadata,
    PaperReferralClient,
    NASPaperIntegrator,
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

from nas.workflow import (
    GitInfo,
    GitWorkflow as CoreGitWorkflow,
    hash_config,
    generate_experiment_name,
    format_experiment_branch,
)

from nas.analysis import (
    ComparisonResult as AnalysisComparisonResult,
    ArchitectureComparator as AnalysisArchitectureComparator,
    MetricsDashboard as AnalysisMetricsDashboard,
    export_comparison_results,
)

from nas.emergent import (
    EmergentMutationConfig as EmergentMutationConfig,
    EmergentMutationOperator,
    EmergentLayerBirth as EmergentLayerBirth,
    EmergentLayerDeath as EmergentLayerDeath,
    EmergentOperatorSwap as EmergentOperatorSwap,
    EmergentLatentInteraction as EmergentLatentInteraction,
    EmergentArchitecturalCompression as EmergentArchitecturalCompression,
    EmergentSINDyLibraryMutation as EmergentSINDyLibraryMutation,
    EmergentSkipConnection as EmergentSkipConnection,
    EmergentOperatorLibrarySearch as EmergentOperatorLibrarySearch,
    SearchIterationResult as EmergentSearchIterationResult,
    EmergentSearchConfig,
    EmergentSearchAgent as EmergentSearchAgent,
    create_emergent_agent as emergent_create_emergent_agent,
    EmergentEvolutionaryAgent,
)

from nas.literature import (
    PaperMetadata as LiteraturePaperMetadata,
    PaperReferralClient as LiteraturePaperReferralClient,
    NASPaperIntegrator as LiteratureNASPaperIntegrator,
    quick_search,
    explore_sindy_architectures,
)

__all__ = [
    # Legacy exports (deprecated but supported for backward compatibility)
    "ExperimentTracker",
    "ExperimentRecord",
    "SearchSpace",
    "HyperparameterRange",
    "BaseSearchAlgorithm",
    "GridSearch",
    "RandomSearch",
    "BayesianOptimization",
    "EvolutionarySearch",
    "SINDySpecificSearch",
    "create_search_algorithm",
    "NASAgent",
    "AgentConfig",
    "SearchIterationResult",
    "SearchSpaceFactory",
    "GitWorkflow",
    "ArchitectureComparator",
    "MetricsDashboard",
    "EmergentSearchAgent",
    "EmergentMutationConfig",
    "create_emergent_agent",
    "EmergentLayerBirth",
    "EmergentLayerDeath",
    "EmergentOperatorSwap",
    "EmergentLatentInteraction",
    "EmergentArchitecturalCompression",
    "EmergentSINDyLibraryMutation",
    "EmergentSkipConnection",
    "EmergentOperatorLibrarySearch",
    "PaperMetadata",
    "PaperReferralClient",
    "NASPaperIntegrator",
    # Core exports (new modular structure)
    "CoreHyperparameterRange",
    "CoreSearchSpace",
    "CoreBaseSearchAlgorithm",
    "CoreGridSearch",
    "CoreRandomSearch",
    "CoreBayesianOptimization",
    "CoreEvolutionarySearch",
    "CoreSINDySpecificSearch",
    "core_create_search_algorithm",
    "SINDySearchSpaces",
    "StorageExperimentTracker",
    "StorageExperimentRecord",
    "ExecutionNASAgent",
    "ExecutionAgentConfig",
    "SINDyModelAdapter",
    "SINDyTrainerAdapter",
    "ModelConfig",
    "PyTorchSINDyModelAdapter",
    "PyTorchSINDyTrainerAdapter",
    # Workflow exports (new modular structure)
    "GitInfo",
    "CoreGitWorkflow",
    "hash_config",
    "generate_experiment_name",
    "format_experiment_branch",
    # Analysis exports (new modular structure)
    "AnalysisComparisonResult",
    "AnalysisArchitectureComparator",
    "AnalysisMetricsDashboard",
    "export_comparison_results",
    # Emergent exports (new modular structure)
    "EmergentSearchIterationResult",
    "EmergentSearchConfig",
    "EmergentMutationOperator",
    "emergent_create_emergent_agent",
    "EmergentEvolutionaryAgent",
    # Literature exports (new modular structure)
    "LiteraturePaperMetadata",
    "LiteraturePaperReferralClient",
    "LiteratureNASPaperIntegrator",
    "quick_search",
    "explore_sindy_architectures",
]
