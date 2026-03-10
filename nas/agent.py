"""NAS Agent orchestration for Neural Architecture Search.

DEPRECATED: This module is deprecated and re-exports from nas.execution.*
Please use the new modular structure instead:
    from nas.execution import NASAgent, AgentConfig, SearchIterationResult

Provides high-level interface for running NAS experiments with automated workflows:
- Agent lifecycle management
- Experiment execution tracking
- Automated hyperparameter exploration with actual training integration
"""

# Re-export from modular structure for backward compatibility
from nas.execution.agent import (
    AgentStatus,
    AgentConfig,
    SearchIterationResult,
    NASAgent,
    BatchSearchRunner,
)

__all__ = [
    'AgentStatus',
    'AgentConfig',
    'SearchIterationResult',
    'NASAgent',
    'BatchSearchRunner',
]
