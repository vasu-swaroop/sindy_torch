"""Architecture comparison framework for NAS experiments.

DEPRECATED: This module is deprecated and re-exports from nas.analysis.*

Please use the new modular structure instead:
    from nas.analysis import ArchitectureComparator, MetricsDashboard

Provides tools for comparing different architecture configurations:
- Visual comparison of metrics
- Statistical analysis
- Pareto front identification
"""

# Re-export from new modular structure for backward compatibility
from nas.analysis.comparison import (
    ComparisonResult,
    ArchitectureComparator,
    MetricsDashboard,
    export_comparison_results,
)

__all__ = [
    "ComparisonResult",
    "ArchitectureComparator",
    "MetricsDashboard",
    "export_comparison_results",
]
