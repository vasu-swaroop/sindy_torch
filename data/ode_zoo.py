import numpy as np
from typing import Sequence

def pendulum_ode(z: Sequence[float], t: float) -> list[float]:
    """
    Simple nonlinear pendulum:
    dz/dt = [v, -sin(theta)]
    """
    return [z[1], -np.sin(z[0])]


def harmonic_oscillator_ode(z: Sequence[float], t: float, omega: float = 1.0) -> list[float]:
    """
    Simple harmonic oscillator:
    dz/dt = [v, -omega^2 * x]
    """
    x, v = z
    return [v, -omega * omega * x]


def lorenz_ode(z: Sequence[float], t: float, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0/3.0) -> list[float]:
    """
    Lorenz system:
    dx/dt = sigma * (y - x)
    dy/dt = x * (rho - z) - y
    dz/dt = x * y - beta * z
    """
    x, y, z_ = z
    return [
        sigma * (y - x),
        x * (rho - z_) - y,
        x * y - beta * z_
    ]
