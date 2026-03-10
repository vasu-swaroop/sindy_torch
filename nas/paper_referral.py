"""Literature search and orthogonal exploration utilities.

DEPRECATED: This module is deprecated and re-exports from nas.literature.*

Please use the new modular structure instead:
    from nas.literature import PaperReferralClient, NASPaperIntegrator

Provides agentic orthogonal exploration through paper referral integration:
- arXiv search for recent SINDy/autoencoder papers
- Semantic Scholar API integration (simulated)
- Automatic citation graph exploration
- Research direction suggestions
"""

# Re-export from new modular structure for backward compatibility
from nas.literature.paper_referral import (
    PaperMetadata,
    PaperReferralClient,
    NASPaperIntegrator,
    quick_search,
    explore_sindy_architectures,
)

__all__ = [
    "PaperMetadata",
    "PaperReferralClient",
    "NASPaperIntegrator",
    "quick_search",
    "explore_sindy_architectures",
]
