"""Emergent Architecture Search - Non-traditional NAS operators.

DEPRECATED: This module is deprecated and re-exports from nas.emergent.*

Please use the new modular structure instead:
    from nas.emergent import (
        EmergentMutationOperator,
        EmergentLayerBirth,
        EmergentLayerDeath,
        EmergentOperatorSwap,
        EmergentLatentInteraction,
        create_emergent_agent,
        EmergentSearchAgent,
    )

Implements the emergent architecture search vision for discovering
unconventional architectures beyond fixed templates:
- Layer birth/death during search
- Operator-level mutation (swap activation functions)
- Exotic latent structures (multiplicative, gated interactions)
- Architectural compression under sparsity pressure
"""

# Re-export from new modular structure for backward compatibility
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

from nas.emergent.agent import (
    SearchIterationResult,
    EmergentSearchConfig,
    EmergentSearchAgent,
    create_emergent_agent,
    EmergentEvolutionaryAgent,
)

# Re-export all classes from the legacy file for backward compatibility
class LegacyEmergentSearchAgent:
    """Legacy emergent search agent (deprecated).

    Use EmergentSearchAgent from nas.emergent.agent instead.
    This wrapper exists only for backward compatibility during transition.
    """

    def __init__(self, *args, **kwargs):
        import warnings
        warnings.warn(
            "LegacyEmergentSearchAgent is deprecated. "
            "Use EmergentSearchAgent from nas.emergent.agent instead.",
            DeprecationWarning,
            stacklevel=2
        )
        self._agent = EmergentSearchAgent(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._agent, name)


__all__ = [
    # Operator classes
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
    # Agent classes
    "SearchIterationResult",
    "EmergentSearchConfig",
    "EmergentSearchAgent",
    "create_emergent_agent",
    "EmergentEvolutionaryAgent",
    # Legacy for backward compat
    "LegacyEmergentSearchAgent",
]
