"""Ground-truth dynamical systems and trajectory data generation."""
from __future__ import annotations

import numpy as np

from .solvers import integrate


def damped_duffing(z, t=0.0):
    """Damped Duffing oscillator: x' = v, v' = -x - 0.05 v - 0.5 x^3.

    A nonlinear oscillator whose amplitude decays while its frequency
    depends on amplitude -- a harder target than a linear spiral, and a
    fair test of whether the learned vector field (not just the training
    curve) is right, which is what extrapolation checks.
    """
    z = np.asarray(z, dtype=float)
    x, v = z[..., 0], z[..., 1]
    return np.stack([v, -x - 0.05 * v - 0.5 * x ** 3], axis=-1)


def linear_spiral(z, t=0.0):
    """Linear spiral sink: dz/dt = [[-0.1, -1], [1, -0.1]] z."""
    z = np.asarray(z, dtype=float)
    a = np.array([[-0.1, -1.0], [1.0, -0.1]])
    return z @ a.T


def sample_initial_conditions(n, seed=0, r_min=0.6, r_max=1.6):
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.0, 2.0 * np.pi, n)
    radii = rng.uniform(r_min, r_max, n)
    return np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)


def generate_trajectories(system, z0_batch, ts, fine_substeps=20):
    """Reference trajectories via RK4 with small substeps (near-exact).

    Returns array (batch, len(ts), state_dim).
    """
    return np.stack(
        [integrate(system, z0, ts, method="rk4", substeps=fine_substeps)
         for z0 in z0_batch]
    )
