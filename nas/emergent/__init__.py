"""Emergent Architecture Search for NAS.

Implements agentic mutation operators for discovering non-traditional architectures:
- Layer birth/death (adding/removing hidden layers)
- Operator swaps (changing activation functions dynamically)
- Latent interactions (multiplicative, gated structures)
- Architectural compression (reducing under sparsity pressure)
"""

from .operators import (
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

from .agent import (
    SearchIterationResult,
    EmergentSearchConfig,
    EmergentSearchAgent,
    create_emergent_agent,
    EmergentEvolutionaryAgent,
)

__all__ = [
    # Operators module
    "EmergentMutationConfig",
    "EmergentMutationOperator",
    "EmergentLayerBirth",
    "EmergentLayerDeath",
    "EmergentOperatorSwap",
    "EmergentLatentInteraction",
    "EmergentArchitecturalCompression",
    "EmergentSINDyLibraryMutation",
    "EmergentSkipConnection",
    "EmergentOperatorLibrarySearch",
    # Agent module
    "SearchIterationResult",
    "EmergentSearchConfig",
    "EmergentSearchAgent",
    "create_emergent_agent",
    "EmergentEvolutionaryAgent",
]
