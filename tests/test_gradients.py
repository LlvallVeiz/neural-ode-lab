import unittest

import numpy as np

from neural_ode import NeuralODE
from neural_ode.systems import (damped_duffing, generate_trajectories,
                                sample_initial_conditions)


def gradcheck(method):
    """Compare exact backprop-through-solver gradients to finite differences."""
    model = NeuralODE(hidden_dim=8, method=method, seed=3)
    ts = np.arange(0.0, 1.01, 0.2)
    z0 = sample_initial_conditions(4, seed=1)
    targets = generate_trajectories(damped_duffing, z0, ts)
    _, grads = model.loss_and_grad(z0, ts, targets)
    analytic = model.dynamics.flat_grads(grads)
    base = model.dynamics.flat_params().copy()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(base), 16, replace=False)
    eps = 1e-6
    numeric = []
    for i in idx:
        p = base.copy(); p[i] += eps
        model.dynamics.set_flat_params(p)
        loss_plus, _ = model.loss_and_grad(z0, ts, targets)
        p = base.copy(); p[i] -= eps
        model.dynamics.set_flat_params(p)
        loss_minus, _ = model.loss_and_grad(z0, ts, targets)
        numeric.append((loss_plus - loss_minus) / (2 * eps))
    model.dynamics.set_flat_params(base)
    return np.max(np.abs(np.array(numeric) - analytic[idx]))


class TestGradients(unittest.TestCase):
    def test_rk4_backprop_gradcheck(self):
        self.assertLess(gradcheck("rk4"), 1e-7)

    def test_euler_backprop_gradcheck(self):
        self.assertLess(gradcheck("euler"), 1e-7)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            NeuralODE(method="bdf")


if __name__ == "__main__":
    unittest.main()
