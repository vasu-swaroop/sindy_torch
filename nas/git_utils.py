"""Git workflow utilities for experiment management.

DEPRECATED: This module is deprecated and re-exports from nas.workflow.*

Please use the new modular structure instead:
    from nas.workflow import GitWorkflow, hash_config, generate_experiment_name

Provides automated git operations for NAS:
- Create experiment branches automatically
- Track commit hashes for reproducibility
- Compare and merge experiments
- Tag successful runs
"""

# Re-export from new modular structure for backward compatibility
from nas.workflow.git_utils import (
    GitInfo,
    GitWorkflow,
    hash_config,
    generate_experiment_name,
    format_experiment_branch,
    list_experiments,
    clean_experiments,
)

__all__ = [
    "GitInfo",
    "GitWorkflow",
    "hash_config",
    "generate_experiment_name",
    "format_experiment_branch",
    "list_experiments",
    "clean_experiments",
]
