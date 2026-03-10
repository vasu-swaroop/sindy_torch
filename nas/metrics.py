"""Metrics collection and aggregation for NAS experiments.

Provides comprehensive metrics tracking for SINDy model discovery:
- Reconstruction quality (MSE, MAE)
- Sparsity metrics (L1 norm, active coefficients)
- Dynamics learning (latent consistency, coefficient recovery)
- Classification performance (if applicable)
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import json


@dataclass
class TrainingMetrics:
    """Single-step training metrics."""
    epoch: int
    reconstruction_loss: float
    sindy_z_loss: float
    sindy_x_loss: float
    classification_loss: Optional[float] = None
    sindy_regularization: Optional[float] = None
    total_loss: float = 0.0
    learning_rate: float = 0.0
    training_time: Optional[float] = None  # seconds for this epoch

    @classmethod
    def from_step(
        cls,
        epoch: int,
        recon_loss: float,
        sindy_z: float,
        sindy_x: float,
        class_loss: Optional[float] = None,
        reg: Optional[float] = None,
        total: float = 0.0,
        lr: float = 0.0,
        time: Optional[float] = None
    ) -> "TrainingMetrics":
        return cls(
            epoch=epoch,
            reconstruction_loss=recon_loss,
            sindy_z_loss=sindy_z,
            sindy_x_loss=sindy_x,
            classification_loss=class_loss,
            sindy_regularization=reg,
            total_loss=total,
            learning_rate=lr,
            training_time=time
        )


@dataclass
class FinalMetrics:
    """Final aggregated metrics for an experiment."""
    experiment_id: int
    epochs_completed: int
    final_reconstruction_loss: float
    final_sindy_z_loss: float
    final_sindy_x_loss: float

    # Sparsity metrics
    l1_norm_coefficients: float
    num_active_coefficients: int
    sparsity_ratio: float

    # Dynamics quality
    latent_velocity_mse: Optional[float] = None
    coefficient_recovery_accuracy: Optional[float] = None

    # Classification (if applicable)
    classification_accuracy: Optional[float] = None
    classification_f1_score: Optional[float] = None

    # Architecture summary
    latent_dim: int
    poly_order: int
    model_orders: list  # per-dimension model orders
    num_parameters: int

    # Timing
    total_training_time: float

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class MetricCollector:
    """Collects and aggregates metrics during training."""

    def __init__(self, experiment_id: int):
        self.experiment_id = experiment_id
        self.training_history: List[TrainingMetrics] = []
        self.final_metrics: Optional[FinalMetrics] = None
        self.start_time: Optional[datetime] = None

    def record_epoch(self, metrics: TrainingMetrics):
        """Record metrics for an epoch."""
        self.training_history.append(metrics)

    def get_training_curve(
        self,
        metric_name: str = 'total_loss'
    ) -> Tuple[List[int], List[float]]:
        """Get time series data for a specific metric."""
        if not self.training_history:
            return [], []

        epochs = [m.epoch for m in self.training_history]
        values = [getattr(m, metric_name) for m in self.training_history]
        return epochs, values

    def get_best_epoch(self, metric_name: str = 'reconstruction_loss') -> TrainingMetrics:
        """Find the epoch with best value for a metric."""
        if not self.training_history:
            raise ValueError("No training history available")

        best_idx = 0
        best_value = float('inf')

        for i, metrics in enumerate(self.training_history):
            value = getattr(metrics, metric_name)
            if value < best_value:
                best_value = value
                best_idx = i

        return self.training_history[best_idx]

    def compute_final_metrics(
        self,
        architecture_summary: Dict[str, Any],
        trained_model: Any
    ) -> FinalMetrics:
        """Compute final aggregated metrics after training."""
        if not self.training_history:
            raise ValueError("No training history available")

        # Extract best epoch info
        best_epoch = self.get_best_epoch('total_loss')

        # Sparsity analysis
        l1_norm = trained_model.sindy.coefficients.data.abs().sum().item()

        # Active coefficients (after thresholding)
        active_mask = trained_model.sindy.coefficient_mask.bool()
        num_active = active_mask.sum().item()
        total_params = trained_model.sindy.coefficients.numel()
        sparsity_ratio = 1.0 - (num_active / total_params)

        # Model parameters count
        num_params = sum(p.numel() for p in trained_model.parameters())

        return FinalMetrics(
            experiment_id=self.experiment_id,
            epochs_completed=best_epoch.epoch,
            final_reconstruction_loss=best_epoch.reconstruction_loss,
            final_sindy_z_loss=best_epoch.sindy_z_loss,
            final_sindy_x_loss=best_epoch.sindy_x_loss,
            l1_norm_coefficients=l1_norm,
            num_active_coefficients=num_active,
            sparsity_ratio=sparsity_ratio,
            latent_dim=architecture_summary['latent_dim'],
            poly_order=architecture_summary['poly_order'],
            model_orders=architecture_summary.get('model_orders', []),
            num_parameters=num_params,
            total_training_time=self._calculate_total_training_time()
        )

    def _calculate_total_training_time(self) -> float:
        """Calculate total training time from history."""
        if not self.training_history:
            return 0.0

        times = [m.training_time for m in self.training_history if m.training_time]
        return sum(times) if times else 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        result = {
            'training_history_epochs': len(self.training_history),
            'best_epoch': self.get_best_epoch('total_loss').epoch if self.training_history else 0,
            'final_metrics': self.final_metrics.to_dict() if self.final_metrics else None
        }

        # Add summary metrics from history
        if self.training_history:
            result['final_reconstruction_loss'] = self.training_history[-1].reconstruction_loss
            result['final_total_loss'] = self.training_history[-1].total_loss
            result['training_time_per_epoch_avg'] = (
                sum(m.training_time or 0 for m in self.training_history) /
                len(self.training_history) if self.training_history else 0
            )

        return result


class MetricsAggregator:
    """Aggregate metrics across multiple experiments for comparison."""

    def __init__(self):
        self.experiments: Dict[int, FinalMetrics] = {}

    def add_experiment(self, experiment_id: int, metrics: FinalMetrics):
        """Add an experiment's final metrics."""
        self.experiments[experiment_id] = metrics

    def compare_by_sparsity(self, min_epochs: int = 50) -> List[Tuple[int, FinalMetrics]]:
        """Rank experiments by sparsity ratio (higher is better), filtered by minimum epochs."""
        eligible = [
            (exp_id, m) for exp_id, m in self.experiments.items()
            if m.epochs_completed >= min_epochs
        ]

        # Sort by sparsity (descending - more sparse is better for interpretability)
        return sorted(eligible, key=lambda x: x[1].sparsity_ratio, reverse=True)

    def compare_by_accuracy(self) -> List[Tuple[int, FinalMetrics]]:
        """Rank experiments by reconstruction accuracy (lower is better)."""
        # Sort by final reconstruction loss (ascending - lower is better)
        return sorted(
            self.experiments.items(),
            key=lambda x: x[1].final_reconstruction_loss
        )

    def compare_tradeoff(self) -> List[Tuple[int, FinalMetrics]]:
        """Rank by Pareto front: balance between accuracy and sparsity."""
        experiments = list(self.experiments.items())

        # Normalize metrics to [0, 1] range for combination
        recon_losses = [m.final_reconstruction_loss for _, m in experiments]
        max_recon = max(recon_losses) if recon_losses else 1

        sparsities = [m.sparsity_ratio for _, m in experiments]
        max_sparse = max(sparsities) if sparsities else 1

        # Combined score: lower recon loss + higher sparsity
        scored = []
        for exp_id, m in experiments:
            normalized_recon = m.final_reconstruction_loss / (max_recon or 1)
            score = normalized_recon - 0.5 * m.sparsity_ratio  # Favor both low loss and high sparsity
            scored.append((exp_id, m, score))

        # Sort by score (ascending - lower is better)
        return sorted(scored, key=lambda x: x[2])

    def get_statistics(self, metric_name: str) -> Dict[str, float]:
        """Compute statistics for a specific metric across all experiments."""
        if not self.experiments:
            return {}

        values = [getattr(m, metric_name) for m in self.experiments.values()]

        if not values:
            return {}

        return {
            'mean': sum(values) / len(values),
            'min': min(values),
            'max': max(values),
            'std': (sum((x - sum(values)/len(values))**2 for x in values) / len(values)) ** 0.5,
            'count': len(values)
        }

    def group_by_architecture(
        self,
        latent_dims: List[int],
        poly_orders: List[int]
    ) -> Dict[str, List[Tuple[int, FinalMetrics]]]:
        """Group experiments by architecture configuration."""
        groups = {}

        for exp_id, metrics in self.experiments.items():
            key = f"latent_{metrics.latent_dim}_poly_{metrics.poly_order}"

            if key not in groups:
                groups[key] = []
            groups[key].append((exp_id, metrics))

        # Sort each group by reconstruction loss
        for key in groups:
            groups[key] = sorted(
                groups[key],
                key=lambda x: x[1].final_reconstruction_loss
            )

        return groups


def compute_feature_library_statistics(model) -> Dict[str, Any]:
    """Analyze SINDy coefficient structure.

    Returns statistics about learned coefficients per latent dimension.
    """
    coeff_data = model.sindy.coefficients.data.abs().cpu().numpy()
    mask_data = model.sindy.coefficient_mask.bool().cpu().numpy()

    stats = {
        'library_size': model.sindy.library_size,
        'latent_dim': len(coeff_data),
        'coefficient_stats': [],
        'active_terms_per_dimension': []
    }

    for i in range(min(10, len(mask_data))):  # Show first 10 dimensions
        dim_coeffs = coeff_data[i]
        dim_mask = mask_data[i]

        stats['coefficient_stats'].append({
            'dimension': i,
            'mean_active_coefficient': float(dim_coeffs[dim_mask].mean()),
            'max_coefficient': float(dim_coeffs.max()),
            'nonzero_count': int(dim_mask.sum())
        })

        stats['active_terms_per_dimension'].append(int(dim_mask.sum()))

    return stats


def compute_dynamics_consistency_metrics(
    model,
    x: Any,  # trajectory data [B, T, D] or similar
    dt: float = 1.0
) -> Dict[str, float]:
    """Compute metrics about latent dynamics consistency.

    For a learned SINDy model, verify that dz/dt ≈ W * phi(z) where W are coefficients.
    """
    with torch.no_grad():
        z = model.encoder(x).unsqueeze(-1)  # Ensure proper shape for library
        feature_matrix = model.sindy(z)

        # Compute predicted dz from SINDy
        coeff_data = model.sindy.coefficients.data * model.sindy.coefficient_mask.data
        dz_pred = feature_matrix @ coeff_data

        # For a good latent representation, dz/dt should be sparse and stable
        # This is a placeholder - actual implementation depends on data format

    return {
        'predicted_velocity_norm': float(dz_pred.norm().item()),
        # Additional dynamics metrics would go here
    }


def validate_config_metrics(config: dict) -> List[str]:
    """Validate that a config has required metrics keys.

    Returns list of missing/invalid metric names.
    """
    required_metrics = [
        'reconstruction_loss', 'sindy_z_loss', 'sindy_x_loss'
    ]

    missing = []
    for metric in required_metrics:
        if metric not in config.get('metrics', {}):
            missing.append(metric)

    return missing
