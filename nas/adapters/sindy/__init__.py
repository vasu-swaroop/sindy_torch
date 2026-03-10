"""SINDy adapter package exports."""

from .interface import (
    # Base interfaces
    SINDyModelAdapter,
    SINDyTrainerAdapter,
    DataLoaderAdapter,
    NASExecutionAdapter,

    # Dataclasses
    TrainingMetrics,
    ModelOutput,
    ModelConfig,
    TrainingConfig,

    # Mock implementations for testing
    MockModelAdapter,
    MockTrainingAdapter,
)

__all__ = [
    'SINDyModelAdapter',
    'SINDyTrainerAdapter',
    'DataLoaderAdapter',
    'NASExecutionAdapter',
    'TrainingMetrics',
    'ModelOutput',
    'ModelConfig',
    'TrainingConfig',
    'MockModelAdapter',
    'MockTrainingAdapter',
]
