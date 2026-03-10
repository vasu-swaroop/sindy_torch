"""Literature search and research direction utilities for NAS."""

from .paper_referral import (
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
