"""Adapter interface for SINDyAE integration.

This module defines the abstract interface that external systems (like SINDyAE)
must implement to be compatible with the NAS agent framework. The adapter pattern
allows the NAS module to function independently of any specific training backend.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, List
import numpy as np


@dataclass
class TrainingMetrics:
    """Standardized metrics output from trained models."""
    reconstruction_loss: float
    sindy_z_loss: float
    l1_norm_coefficients: float
    num_active_coefficients: int
    sparsity_ratio: float
    epochs_completed: int
    total_params: int


@dataclass
class ModelOutput:
    """Standardized model output after training."""
    metrics: TrainingMetrics
    coefficients: np.ndarray
    feature_names: List[str]
    architecture_info: Dict[str, Any]
    checkpoint_path: Optional[str] = None


@dataclass
class ModelConfig:
    """Configuration for SINDyAE model creation."""
    input_dim: int
    latent_dim: int
    poly_order: int
    include_sine: bool = True
    include_exp: bool = True
    include_tan: bool = False
    hidden_widths: List[int] = None
    num_classes: int = 1
    activation: str = 'tanh'


@dataclass
class TrainingConfig:
    """Configuration for SINDyAE training."""
    learning_rate: float = 1e-3
    batch_size: int = 256
    epochs: int = 200
    refinement_epochs: int = 100
    l1_reg_weight: float = 1e-2
    sindy_z_weight: float = 1e-2
    reconstruction_weight: float = 100.0


class SINDyModelAdapter(ABC):
    """Abstract interface for SINDy-compatible models.

    This interface defines the contract that any model implementation must satisfy
    to work with the NAS agent framework. Implementations include:
    - Real PyTorch SINDyAE (sindy_torch)
    - Mock/fake models for testing
    - Alternative frameworks (JAX, TensorFlow, etc.)
    """

    @abstractmethod
    def create_from_config(self, config: ModelConfig) -> 'SINDyModelAdapter':
        """Create a model instance from configuration."""
        pass

    @abstractmethod
    def get_coefficients(self) -> np.ndarray:
        """Extract SINDy coefficient matrix.

        Returns:
            Coefficients array of shape (n_features, latent_dim)
        """
        pass

    @abstractmethod
    def get_feature_names(self) -> List[str]:
        """Get human-readable feature names from library.

        Returns:
            List of feature name strings
        """
        pass

    @abstractmethod
    def get_architecture_info(self) -> Dict[str, Any]:
        """Get architecture details for comparison/logging."""
        pass


class SINDyTrainerAdapter(ABC):
    """Abstract interface for training execution.

    This interface defines how the NAS agent should execute training on models.
    Implementations include:
    - Real PyTorch training (sindy_torch)
    - Simulated/placeholder training for fast testing
    - Distributed training backends
    """

    @abstractmethod
    def train(
        self,
        model_adapter: SINDyModelAdapter,
        config: TrainingConfig,
        training_data: Dict[str, np.ndarray],
        validation_data: Optional[Dict[str, np.ndarray]] = None
    ) -> Tuple[SINDyModelAdapter, TrainingMetrics]:
        """Train a model and return results.

        Args:
            model_adapter: Initial untrained model
            config: Training configuration
            training_data: Dictionary containing 'x' and 'dx' arrays
            validation_data: Optional validation data dict

        Returns:
            Tuple of (trained_model_adapter, metrics)
        """
        pass

    @abstractmethod
    def save_checkpoint(self, model_adapter: SINDyModelAdapter, path: str):
        """Save trained model to disk."""
        pass

    @abstractmethod
    def load_checkpoint(self, path: str) -> SINDyModelAdapter:
        """Load trained model from disk."""
        pass


class DataLoaderAdapter(ABC):
    """Abstract interface for data loading.

    Provides standardized access to trajectory data regardless of source.
    Implementations include:
    - ODE datasets (pendulum, Lorenz, Hénon)
    - Real-world data files
    - Synthetic data generators
    """

    @abstractmethod
    def load_dataset(self, name: str) -> Dict[str, np.ndarray]:
        """Load a dataset by name.

        Args:
            name: Dataset identifier (e.g., 'pendulum', 'lorenz')

        Returns:
            Dictionary with keys: 'x', 'dx', optionally 't', 'classes'
        """
        pass

    @abstractmethod
    def list_datasets(self) -> List[str]:
        """List available dataset names."""
        pass


class NASExecutionAdapter(ABC):
    """High-level adapter for complete NAS workflow execution.

    This adapter wraps the lower-level adapters and provides a simple interface
    for running NAS experiments. The NAS agent uses this to execute trials
    without needing to know implementation details.
    """

    @abstractmethod
    def create_model(self, config: ModelConfig) -> SINDyModelAdapter:
        """Create a model instance."""
        pass

    @abstractmethod
    def train_trial(
        self,
        config_dict: Dict[str, Any],
        training_data: Dict[str, np.ndarray],
        validation_data: Optional[Dict[str, np.ndarray]],
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Run a complete NAS trial.

        Args:
            config_dict: Architecture configuration from search algorithm
            training_data: Training data dict
            validation_data: Validation data dict (optional)
            save_path: Path to save checkpoint

        Returns:
            Dictionary with 'metrics', 'coefficients', and other results
        """
        pass


class MockModelAdapter(SINDyModelAdapter):
    """Mock SINDy model for testing purposes.

    Does not actually train but returns predictable outputs
    based on input configuration. Used for unit tests and
    rapid prototyping without real training overhead.
    """

    def __init__(self, config: ModelConfig):
        self._config = config
        n_features = self._compute_feature_count(config)
        self._coefficients = np.random.randn(n_features, config.latent_dim) * 0.1
        self._feature_names = self._generate_feature_names(config)

    def _compute_feature_count(self, config: ModelConfig) -> int:
        """Compute expected feature count for poly order."""
        latent_dim = config.latent_dim
        n_linear = latent_dim
        n_exp = latent_dim if config.include_exp else 0
        n_sine = latent_dim if config.include_sine else 0
        n_poly = (latent_dim * (latent_dim + 1)) // 2
        return 1 + n_linear + n_exp + n_sine + n_poly

    def _generate_feature_names(self, config: ModelConfig) -> List[str]:
        """Generate feature names for display."""
        names = ['constant']
        for i in range(config.latent_dim):
            names.append(f'z_{i}')
        if config.include_exp:
            for i in range(config.latent_dim):
                names.append(f'exp(z_{i})')
        if config.include_sine:
            for i in range(config.latent_dim):
                names.append(f'sin(z_{i})')
        return names

    def create_from_config(self, config: ModelConfig) -> 'MockModelAdapter':
        """Factory method - returns new mock instance."""
        return MockModelAdapter(config)

    def get_coefficients(self) -> np.ndarray:
        """Return coefficient matrix."""
        return self._coefficients.copy()

    def get_feature_names(self) -> List[str]:
        """Return feature name list."""
        return self._feature_names.copy()

    def get_architecture_info(self) -> Dict[str, Any]:
        """Return architecture details."""
        return {
            'input_dim': self._config.input_dim,
            'latent_dim': self._config.latent_dim,
            'poly_order': self._config.poly_order,
            'include_sine': self._config.include_sine,
            'include_exp': self._config.include_exp,
            'feature_count': len(self._feature_names)
        }


class MockTrainingAdapter(SINDyTrainerAdapter):
    """Mock training adapter for fast testing.

    Simulates training without actual computation. The model's coefficients
    are initialized with small random values and remain unchanged (no real training).
    This allows rapid iteration during NAS algorithm development.
    """

    def train(
        self,
        model_adapter: SINDyModelAdapter,
        config: TrainingConfig,
        training_data: Dict[str, np.ndarray],
        validation_data: Optional[Dict[str, np.ndarray]] = None
    ) -> Tuple[SINDyModelAdapter, TrainingMetrics]:
        """Simulate training - just return the model with metrics."""
        # In a real implementation, this would train the model
        # For mock: compute synthetic metrics

        coeffs = model_adapter.get_coefficients()
        n_active = int(len(coeffs) * 0.3)  # Simulated 70% sparsity

        metrics = TrainingMetrics(
            reconstruction_loss=0.5,
            sindy_z_loss=0.01,
            l1_norm_coefficients=float(np.sum(np.abs(coeffs))),
            num_active_coefficients=n_active,
            sparsity_ratio=1.0 - (n_active / len(coeffs)) if len(coeffs) > 0 else 0.0,
            epochs_completed=config.epochs + config.refinement_epochs,
            total_params=len(coeffs) * model_adapter.get_architecture_info()['latent_dim']
        )

        return model_adapter, metrics

    def save_checkpoint(self, model_adapter: SINDyModelAdapter, path: str):
        """Mock save - just create empty file."""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write('mock checkpoint')

    def load_checkpoint(self, path: str) -> SINDyModelAdapter:
        """Mock load - return new mock model."""
        from .interface import MockModelAdapter, ModelConfig
        config = ModelConfig(
            input_dim=2, latent_dim=8, poly_order=2
        )
        return MockModelAdapter(config)
