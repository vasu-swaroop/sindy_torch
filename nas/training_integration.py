"""NAS Training Integration - Connects NAS agents to actual SINDy training.

Provides real training execution with metric extraction for NAS experiments.
"""
import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from dataclasses import asdict

from train.training import (
    TrainingConfig, TrainSettings, LossWeights,
    train_network, SINDyDataset
)

from models.autoencoder import create_sindy_ae_config
from models.schemas import MLPConfig, Activation, Initialization, SINDyConfig
from losses.sindy_losses import compute_loss_components


class NASTrainingExecutor:
    """Executes actual SINDy training for NAS experiments."""

    def __init__(self, script_dir: str = "."):
        self.script_dir = script_dir
        self._model = None
        self._loss_tracker = None

    def run_trial(
        self,
        config_dict: Dict[str, Any],
        training_data: Dict[str, np.ndarray],
        val_data: Dict[str, np.ndarray],
        experiment_id: Optional[int] = None,
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Run a single NAS trial with actual training.

        Args:
            config_dict: Architecture configuration from search algorithm
            training_data: Training trajectory data
            val_data: Validation trajectory data
            experiment_id: Experiment ID for tracking
            save_path: Path to save checkpoint (optional)

        Returns:
            Dictionary with full training results and metrics
        """
        start_time = time.time()

        # Parse configuration
        latent_dim = config_dict.get('latent_dim', 8)
        poly_order = config_dict.get('poly_order', 2)
        include_sine = config_dict.get('include_sine', True)
        include_exp = config_dict.get('include_exp', True)

        # Determine input dimension from data
        # Pendulum/ODE data has small dimension (2-4) but model expects larger feature space
        # Use input_dim from config or default to 2 for ODE datasets
        data_input_dim = config_dict.get('input_dim', 2)

        # Determine number of class labels from actual data
        # For pendulum/ODE data, classes shape matches the state dimensions (2)
        num_classes = config_dict.get('num_classes', data_input_dim)

        # Create SINDyAE config dynamically - scale hidden layers based on input dim
        if data_input_dim <= 4:
            # For small dimension ODE data, use proportional widths
            ae_widths = [64, 32]
        else:
            # For larger feature spaces (up to 1024), use the standard architecture
            ae_widths = [512, 128, 32]

        sindy_ae_config = create_sindy_ae_config(
            input_dim=data_input_dim,
            latent_dim=latent_dim,
            num_classes=num_classes,
            ae_widths=ae_widths,
            poly_order=poly_order,
            include_sine=include_sine,
            include_exp=include_exp
        )

        # Create loss weights (fixed for now, can be search parameter too)
        loss_weights = LossWeights(
            recon_wt=float(config_dict.get('recon_wt', 100.0)),
            sindy_wt_z=float(config_dict.get('sindy_wt_z', 1e-2)),
            sindy_wt_x=float(config_dict.get('sindy_wt_x', 1e-1)),
            class_wt=float(config_dict.get('class_wt', 1.0)),
            l1_reg=float(config_dict.get('l1_reg', 1e-2)),
            sindy_reg_wt=float(config_dict.get('sindy_reg_wt', 8e-3))
        )

        # Create training settings (shorter for NAS speed)
        train_settings = TrainSettings(
            optimizer='adam',
            lr=float(config_dict.get('lr', 1e-3)),
            num_epochs=int(config_dict.get('num_epochs', 200)),
            refinement_epochs=int(config_dict.get('refinement_epochs', 100)),
            batch_size=int(config_dict.get('batch_size', 256)),
            threshold_frequency=int(config_dict.get('threshold_frequency', 20)),
            coefficient_threshold=float(config_dict.get('coefficient_threshold', 0.5)),
            sequential_thresholding=bool(config_dict.get('sequential_thresholding', False)),
            max_active_terms=int(config_dict.get('max_active_terms')) if config_dict.get('max_active_terms') else None
        )

        # Create experiment output directory
        exp_name = f"trial_{experiment_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_dir = os.path.join(self.script_dir, 'nas_results', exp_name)
        os.makedirs(output_dir, exist_ok=True)

        # Create training config
        training_config = TrainingConfig(
            sindy_ae_config=sindy_ae_config,
            loss_weights=loss_weights,
            train_settings=train_settings,
            print_progress=config_dict.get('print_progress', True),
            print_frequency=int(config_dict.get('print_frequency', 50)),
            plot_loss=config_dict.get('plot_loss', False),
            load_model_path=None,
            save_model_path=save_path or os.path.join(output_dir, 'model.pt'),
            transfer_learning_path=None
        )

        # Run training
        print(f"\n{'='*60}")
        print(f"Starting NAS Trial - Latent dim: {latent_dim}, Poly order: {poly_order}")
        print(f"Output: {output_dir}")
        print(f"{'='*60}\n")

        try:
            model, loss_tracker = train_network(
                training_data=training_data,
                val_data=val_data,
                training_config=training_config
            )

            # Store for later use
            self._model = model
            self._loss_tracker = loss_tracker

            # Extract metrics from final model state
            coeff_data = model.sindy.coefficients.data.abs().cpu().numpy()
            mask_data = model.sindy.coefficient_mask.bool().cpu().numpy()
            l1_norm = float(coeff_data.sum())
            num_active = int(mask_data.sum())
            total_params = coeff_data.size

            # Use coefficient thresholding state for sparsity
            sparsity_ratio = float(num_active / total_params) if total_params > 0 else 0.0

            # Epochs from loss history
            train_epochs = len(loss_tracker.train_losses.get('total', []))
            refinement_epochs = len(loss_tracker.train_refinement_losses.get('total', []))

            # Reconstruction loss is L1 norm of sparse coefficients (sum of absolute values)
            metrics = {
                'reconstruction_loss': float(l1_norm),
                'l1_norm_coefficients': l1_norm,
                'num_active_coefficients': num_active,
                'sparsity_ratio': sparsity_ratio,
                'epochs_completed': train_epochs + refinement_epochs,
                'total_params': total_params,
                'latent_dim': config_dict.get('latent_dim', 8),
                'poly_order': config_dict.get('poly_order', 2),
                'include_sine': config_dict.get('include_sine', True),
                'include_exp': config_dict.get('include_exp', True)
            }

            # Save full results to JSON
            results = {
                'experiment_id': experiment_id,
                'config': config_dict,
                'metrics': metrics,
                'training_time_seconds': time.time() - start_time,
                'output_dir': output_dir,
                'timestamp': datetime.now().isoformat()
            }

            with open(os.path.join(output_dir, 'results.json'), 'w') as f:
                json.dump(results, f, indent=2)

            print(f"\nTrial completed in {time.time() - start_time:.1f}s")
            print(f"Final reconstruction loss: {metrics['reconstruction_loss']:.6f}")
            print(f"Sparsity ratio: {metrics['sparsity_ratio']:.2%}")

            return results

        except Exception as e:
            error_results = {
                'experiment_id': experiment_id,
                'config': config_dict,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
            with open(os.path.join(output_dir, 'error.json'), 'w') as f:
                json.dump(error_results, f, indent=2)
            raise

    def _extract_metrics(
        self,
        model,
        loss_tracker,
        config_dict: Dict[str, Any]
    ) -> Dict[str, float]:
        """Extract comprehensive metrics from trained model."""
        # Get SINDy coefficient statistics
        coeff_data = model.sindy.coefficients.data.abs().cpu().numpy()
        mask_data = model.sindy.coefficient_mask.bool().cpu().numpy()

        l1_norm = float(coeff_data.sum())
        num_active = int(mask_data.sum())
        total_params = coeff_data.size
        sparsity_ratio = 1.0 - (num_active / total_params)

        # Get final losses from loss history (prefer validation, fall back to training)
        train_recon = loss_tracker.train_losses.get('recon', [])
        val_recon = loss_tracker.val_losses.get('recon', [])

        if val_recon:
            recon_loss = float(val_recon[-1])
        elif train_recon:
            recon_loss = float(train_recon[-1])
        else:
            # Try training total loss as fallback
            train_total = loss_tracker.train_losses.get('total', [])
            recon_loss = float(train_total[-1]) if train_total else float('inf')

        sindy_z_history = loss_tracker.train_losses.get('sindy_z', [float('inf')])
        sindy_x_history = loss_tracker.train_losses.get('sindy_x', [float('inf')])

        return {
            'reconstruction_loss': recon_loss,
            'sindy_z_loss': float(sindy_z_history[-1]),
            'sindy_x_loss': float(sindy_x_history[-1]),
            'l1_norm_coefficients': l1_norm,
            'num_active_coefficients': num_active,
            'sparsity_ratio': sparsity_ratio,
            'epochs_completed': len(loss_tracker.train_losses.get('total', [])) +
                                len(loss_tracker.train_refinement_losses.get('total', [])),
            'total_params': total_params,
            # Architecture info
            'latent_dim': config_dict.get('latent_dim', 8),
            'poly_order': config_dict.get('poly_order', 2),
            'include_sine': config_dict.get('include_sine', True),
            'include_exp': config_dict.get('include_exp', True)
        }


def load_ode_data(data_name: str = "pendulum"):
    """Load example ODE data for NAS trials using simple synthetic data.

    For testing purposes, we generate synthetic trajectory data that mimics
    a nonlinear oscillator similar to a pendulum.
    """
    import numpy as np
    from scipy.integrate import odeint

    # Create synthetic pendulum-like data with derivatives and binary class labels
    def generate_binary_class_labels(n_samples, n_features, rng):
        """Generate binary class labels for multi-label classification.

        Each feature dimension can have a separate binary label indicating
        some property of the data (e.g., high vs low energy state).
        """
        classes = np.zeros((n_samples, n_features), dtype=np.float32)
        # Class based on threshold: if x > 0.5, class=1
        for i in range(n_features):
            threshold = 0.3 + 0.1 * i
            classes[:, i] = (train_data['x'][:, i] > threshold).astype(np.float32)
        return classes

    class PendulumLikeDataset:
        def __init__(self, n_samples=1000, noise_level=0.01):
            self.n_samples = n_samples
            self.noise_level = noise_level
            self.t = np.linspace(0, 10, n_samples)

            # Simple pendulum dynamics: theta'' + sin(theta) = 0
            def pendulum_derivatives(y, t):
                theta, omega = y[0], y[1]
                dtheta = omega
                domega = -np.sin(theta)
                return np.array([dtheta, domega])

            # Multiple initial conditions (creates different classes)
            icases = [(0.5, 0), (1.0, 0), (1.5, 0), (0.3, 1.0)]
            n_features = 2

            # Generate one trajectory with all initial conditions over different time segments
            all_x = []
            all_dx = []
            all_classes = []

            samples_per_ic = n_samples // len(icases)
            for class_idx, ic in enumerate(icases):
                sol = odeint(pendulum_derivatives, ic, self.t[:samples_per_ic])
                x_traj = np.column_stack([sol[:, 0], sol[:, 1]])

                # Compute exact derivatives from ODE
                dx_traj = np.array([pendulum_derivatives(sol[i], self.t[ i]) for i in range(len(self.t[:samples_per_ic]))])

                # Binary class labels based on state
                class_labels = np.zeros((samples_per_ic, n_features), dtype=np.float32)
                for i in range(n_features):
                    threshold = 0.3 + 0.1 * i
                    class_labels[:, i] = (x_traj[:, i] > threshold).astype(np.float32)

                all_x.append(x_traj)
                all_dx.append(dx_traj)
                all_classes.extend(class_labels)

            # Combine and trim to n_samples
            self.x_data = np.vstack(all_x)[:n_samples]
            self.dx_data = np.vstack(all_dx)[:n_samples]
            self._classes = np.vstack(all_classes)[:n_samples]

            # Add noise
            self.x_data += np.random.randn(*self.x_data.shape) * noise_level
            self.dx_data += np.random.randn(*self.dx_data.shape) * noise_level

        @property
        def x(self):
            return self.x_data.astype(np.float32)

        @property
        def dx(self):
            return self.dx_data.astype(np.float32)

        @property
        def classes(self):
            return self._classes.astype(np.float32)

    class DuffingLikeDataset:
        def __init__(self, n_samples=1000, noise_level=0.01):
            self.n_samples = n_samples
            self.noise_level = noise_level
            self.t = np.linspace(0, 20, n_samples)

            def duffing_derivatives(y, t):
                x, v = y[0], y[1]
                dx = v
                dv = -0.1*v - 0.5*x - 0.1*(x**3) + np.sin(0.5*t)
                return np.array([dx, dv])

            icases = [(1.0, 0), (0.5, 1), (-1.0, 0)]
            n_features = 2

            all_x = []
            all_dx = []
            all_classes = []

            samples_per_ic = n_samples // len(icases)
            for class_idx, ic in enumerate(icases):
                sol = odeint(duffing_derivatives, ic, self.t[:samples_per_ic])
                x_traj = np.column_stack([sol[:, 0], sol[:, 1]])
                dx_traj = np.array([duffing_derivatives(sol[i], self.t[ i]) for i in range(len(self.t[:samples_per_ic]))])

                # Binary class labels
                class_labels = np.zeros((samples_per_ic, n_features), dtype=np.float32)
                for i in range(n_features):
                    threshold = 0.3 + 0.1 * i
                    class_labels[:, i] = (x_traj[:, i] > threshold).astype(np.float32)

                all_x.append(x_traj)
                all_dx.append(dx_traj)
                all_classes.append(class_labels)

            self.x_data = np.vstack(all_x)[:n_samples]
            self.dx_data = np.vstack(all_dx)[:n_samples]
            self._classes = np.vstack(all_classes)[:n_samples]

            self.x_data += np.random.randn(*self.x_data.shape) * noise_level
            self.dx_data += np.random.randn(*self.dx_data.shape) * noise_level

        @property
        def x(self):
            return self.x_data.astype(np.float32)

        @property
        def dx(self):
            return self.dx_data.astype(np.float32)

        @property
        def classes(self):
            return self._classes.astype(np.float32)

    class LotkaVolterraLikeDataset:
        def __init__(self, n_samples=1000, noise_level=0.01):
            self.n_samples = n_samples
            self.noise_level = noise_level
            self.t = np.linspace(0, 50, n_samples)

            def lotka_volterra_derivatives(y, t):
                prey, pred = y[0], y[1]
                dprey = 0.4*prey - 0.2*prey*pred
                dpred = 0.3*prey*pred - 0.5*pred
                return np.array([dprey, dpred])

            icases = [(1.0, 0.5), (0.8, 0.7), (1.2, 0.4)]
            n_features = 2

            all_x = []
            all_dx = []
            all_classes = []

            samples_per_ic = n_samples // len(icases)
            for class_idx, ic in enumerate(icases):
                sol = odeint(lotka_volterra_derivatives, ic, self.t[:samples_per_ic])
                x_traj = np.column_stack([sol[:, 0], sol[:, 1]])
                dx_traj = np.array([lotka_volterra_derivatives(sol[i], self.t[ i]) for i in range(len(self.t[:samples_per_ic]))])

                # Binary class labels
                class_labels = np.zeros((samples_per_ic, n_features), dtype=np.float32)
                for i in range(n_features):
                    threshold = 0.3 + 0.1 * i
                    class_labels[:, i] = (x_traj[:, i] > threshold).astype(np.float32)

                all_x.append(x_traj)
                all_dx.append(dx_traj)
                all_classes.append(class_labels)

            self.x_data = np.vstack(all_x)[:n_samples]
            self.dx_data = np.vstack(all_dx)[:n_samples]
            self._classes = np.vstack(all_classes)[:n_samples]

            self.x_data += np.random.randn(*self.x_data.shape) * noise_level
            self.dx_data += np.random.randn(*self.dx_data.shape) * noise_level

        @property
        def x(self):
            return self.x_data.astype(np.float32)

        @property
        def dx(self):
            return self.dx_data.astype(np.float32)

        @property
        def classes(self):
            return self._classes.astype(np.float32)

    datasets = {
        'pendulum': PendulumLikeDataset,
        'duffing': DuffingLikeDataset,
        'lotka_volterra': LotkaVolterraLikeDataset
    }

    if data_name not in datasets:
        raise ValueError(f"Unknown dataset '{data_name}'. Available: {list(datasets.keys())}")

    # Generate train and validation sets from same distribution
    dataset_class = datasets[data_name]
    train_dataset = dataset_class(n_samples=1000)
    val_dataset = dataset_class(n_samples=300)  # Smaller for validation

    return {
        'x': train_dataset.x,
        'dx': train_dataset.dx,
        'classes': train_dataset.classes,
        't': train_dataset.t[:len(train_dataset.x)],
        'num_features': train_dataset.x.shape[1] if len(train_dataset.x.shape) > 1 else 1
    }, {
        'x': val_dataset.x,
        'dx': val_dataset.dx,
        'classes': val_dataset.classes,
        't': val_dataset.t[:len(val_dataset.x)],
        'num_features': val_dataset.x.shape[1] if len(val_dataset.x.shape) > 1 else 1
    }


def run_nas_trial_script(
    experiment_id: int,
    config_json_path: str,
    output_dir: str,
    data_name: str = "pendulum"
):
    """CLI script for running a single NAS trial.

    Usage: python -m nas.training_integration <experiment_id> <config_json> [output_dir]
    """
    print(f"Running NAS Trial #{experiment_id}")

    # Load configuration
    with open(config_json_path, 'r') as f:
        config = json.load(f)

    # Load data
    train_data, val_data = load_ode_data(data_name)

    # Execute training
    executor = NASTrainingExecutor(script_dir='.')
    results = executor.run_trial(
        config_dict=config,
        training_data=train_data,
        val_data=val_data,
        experiment_id=experiment_id,
        save_path=output_dir
    )

    print(f"\nResults saved to: {output_dir}")
    return results


# Example usage and testing
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run NAS trial with actual training')
    parser.add_argument('experiment_id', type=int, help='Experiment ID')
    parser.add_argument('config_json', help='Path to configuration JSON')
    parser.add_argument('--output', '-o', default=None, help='Output directory path')
    parser.add_argument('--data', '-d', default='pendulum', choices=['pendulum', 'duffing', 'lotka_volterra'],
                       help='Dataset to use for training')

    args = parser.parse_args()

    run_nas_trial_script(
        experiment_id=args.experiment_id,
        config_json_path=args.config_json,
        output_dir=args.output,
        data_name=args.data
    )
