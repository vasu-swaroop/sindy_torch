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

from .pytorch_trainer import (
    PyTorchSINDyModelAdapter,
    PyTorchSINDyTrainerAdapter,
    load_ode_data,
    create_sindy_model_adapter,
    create_sindy_trainer_adapter,
)

__all__ = [
    # Interfaces
    'SINDyModelAdapter',
    'SINDyTrainerAdapter',
    'DataLoaderAdapter',
    'NASExecutionAdapter',

    # Dataclasses
    'TrainingMetrics',
    'ModelOutput',
    'ModelConfig',
    'TrainingConfig',

    # Mock implementations
    'MockModelAdapter',
    'MockTrainingAdapter',

    # PyTorch implementations
    'PyTorchSINDyModelAdapter',
    'PyTorchSINDyTrainerAdapter',
    'load_ode_data',
    'create_sindy_model_adapter',
    'create_sindy_trainer_adapter',
]
