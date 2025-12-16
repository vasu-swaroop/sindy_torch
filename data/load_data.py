from typing import Optional, Union, Dict, Any, Callable, Sequence

import torch
import numpy as np
import importlib
from scipy.integrate import odeint
from torch.utils.data import Dataset

from models.schemas import ODEDataConfig
# Import common ODEs for convenience/defaults
from data.ode_zoo import pendulum_ode


class ODEDataset(Dataset):
    """
    Generic dataset for trajectories produced by an arbitrary ODE.
    
    The dataset will integrate the provided ODE for `n_ics` initial conditions 
    and return flattened samples with keys: 
    'state', 'derivative', 'time', 'trajectory'.
    """

    def __init__(
        self,
        ode_func: Optional[Callable] = None,
        ode_func_path: Optional[str] = None,
        n_ics: int = 10,
        t0: float = 0.0,
        t1: float = 10.0,
        dt: float = 0.02,
        state_dim: int = 1,
        raise_to_dim: Optional[int] = None,
        raise_type: str = "pad_zero",
        stable_alpha: float = 1.0,
        ic_range: Optional[Union[tuple[float, float], Sequence[tuple[float, float]]]] = None,
    ) -> None:
        """
        Initialize the ODE Dataset.

        Args:
            ode_func: Callable implementing the ODE dynamics f(z, t).
            ode_func_path: Import path to the ODE function (e.g., 'module.sub:func').
            n_ics: Number of initial conditions.
            t0: Start time.
            t1: End time.
            dt: Time step.
            state_dim: Dimension of the base ODE state.
            raise_to_dim: If set, embed dynamics into higher dimension.
            raise_type: Strategy for extra dimensions ('pad_zero' or 'stable').
            stable_alpha: Decay rate for 'stable' strategy.
            ic_range: Range for initial conditions [(min, max), ...].
        """
        if ode_func is None and ode_func_path is None:
            raise ValueError("Either ode_func or ode_func_path must be provided")

        # Resolve ODE function from path if not provided directly
        if ode_func is None and ode_func_path is not None:
             ode_func = self._load_ode_func(ode_func_path)

        self.ode_func = ode_func
        self.t0 = t0
        self.t1 = t1
        self.dt = dt
        self.t = np.arange(self.t0, self.t1, self.dt)
        self.n_ics = int(n_ics)
        self.state_dim = int(state_dim)
        self.raise_to_dim = int(raise_to_dim) if raise_to_dim is not None else None
        self.raise_type = raise_type
        self.stable_alpha = stable_alpha

        # Configure initial condition ranges
        if ic_range is None:
            # Default to [-1, 1] per dimension
            self.ic_range = [(-1.0, 1.0)] * self.state_dim
        elif isinstance(ic_range, tuple) and len(ic_range) == 2 and isinstance(ic_range[0], (int, float)):
             # Apply single tuple to all dimensions
            self.ic_range = [ic_range] * self.state_dim
        else:
            self.ic_range = ic_range

        # Generate data
        self._generate_data()

    def _load_ode_func(self, path: str) -> Callable:
        """Import callable from string path."""
        if ":" in path:
            mod_path, func_name = path.split(":", 1)
        elif "::" in path:
            mod_path, func_name = path.split("::", 1)
        else:
            mod_path, _, func_name = path.rpartition(".")
        
        mod = importlib.import_module(mod_path)
        return getattr(mod, func_name)

    def _generate_data(self) -> None:
        """Simulate the ODE and populate dataset tensors."""
        # storage for simulation results
        z = np.zeros((self.n_ics, self.t.size, self.state_dim))
        dz = np.zeros_like(z)

        # Pre-compile list of ranges for speed if needed, but this is fine
        ic_ranges_list = list(self.ic_range)
        # Ensure we have enough ranges for state_dim
        if len(ic_ranges_list) < self.state_dim:
             # Extend with last range if short (broadcasting-like)
            ic_ranges_list.extend([ic_ranges_list[-1]] * (self.state_dim - len(ic_ranges_list)))

        for i in range(self.n_ics):
            # Sample random initial condition
            z0 = np.array([
                (r[1] - r[0]) * np.random.rand() + r[0] for r in ic_ranges_list[:self.state_dim]
            ])
            
            # Integrate ODE
            z[i] = odeint(self.ode_func, z0, self.t)
            
            # Compute derivatives
            # Note: odeint expects func(y, t), we assume self.ode_func follows this
            dz[i] = np.array([self.ode_func(z[i, j], self.t[j]) for j in range(len(self.t))])

        # Optionally embed in higher dimension
        if self.raise_to_dim is not None and self.raise_to_dim > self.state_dim:
            z, dz = self._raise_dimension(z, dz)

        # Flatten and convert to torch tensors
        n_flat = self.n_ics * self.t.size
        self.state = torch.from_numpy(z.reshape((n_flat, -1))).float()
        self.derivative = torch.from_numpy(dz.reshape((n_flat, -1))).float()
        
        # Create metadata tensors
        self.time = torch.from_numpy(
            np.tile(self.t, self.n_ics).reshape(n_flat, 1)
        ).float()
        
        self.trajectory = torch.from_numpy(
            np.repeat(np.arange(self.n_ics), self.t.size)
        ).long()
        
        self.n_samples = self.state.shape[0]

    def _raise_dimension(self, z: np.ndarray, dz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Augment state with extra dimensions (zeros or stable decay)."""
        extra = self.raise_to_dim - self.state_dim
        z_extra = np.zeros((self.n_ics, self.t.size, extra))
        dz_extra = np.zeros_like(z_extra)
        
        if self.raise_type == "stable":
            # Dynamics: dx_extra/dt = -alpha * x_extra
            # Since initialized to zero, they stay zero, but derivatives should reflect the equation
            # if we perturb them later. For now, z=0 => dz=0. 
            pass  
            
        z_out = np.concatenate([z, z_extra], axis=-1)
        dz_out = np.concatenate([dz, dz_extra], axis=-1)
        return z_out, dz_out

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            'state': self.state[idx],
            'derivative': self.derivative[idx],
            'time': self.time[idx].unsqueeze(0),
            'trajectory': self.trajectory[idx],
        }


def build_dataset(data_cfg:ODEDataConfig) -> ODEDataset:
    """
    Factory function for dataset creation.

    Args:
        data_cfg: Configuration object. Can be:
            1. A dictionary (legacy pendulum config or generic dict).
            2. An ODEDataConfig instance.

    Returns:
        An instantiated ODEDataset.
    """

    if isinstance(data_cfg, ODEDataConfig):
        # Structured config -> Generic ODE
        return ODEDataset(
            ode_func=data_cfg.ode_func,
            ode_func_path=data_cfg.ode_func_path,
            n_ics=data_cfg.n_ics,
            t0=data_cfg.t0,
            t1=data_cfg.t1,
            dt=data_cfg.dt,
            state_dim=data_cfg.state_dim,
            raise_to_dim=data_cfg.raise_to_dim,
            raise_type=data_cfg.raise_type,
            stable_alpha=data_cfg.stable_alpha,
            ic_range=data_cfg.ic_range,
        )

    raise TypeError(
        f"Invalid data_cfg type: {type(data_cfg)}. "
    )