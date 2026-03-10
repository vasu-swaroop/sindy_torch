"""Experiment tracking system for Neural Architecture Search.

DEPRECATED: This module is deprecated and re-exports from nas.storage.*
Please use the new modular structure instead:
    from nas.storage import ExperimentTracker, ExperimentRecord

Provides SQLite-based tracking of experiments, metrics storage, and comparison capabilities.
"""

# Re-export from modular structure for backward compatibility
from nas.storage.experiment_tracker import (
    ExperimentRecord,
    ExperimentTracker,
)

__all__ = ['ExperimentRecord', 'ExperimentTracker']
