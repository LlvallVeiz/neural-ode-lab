"""MLP dynamics f_theta(z, t) with hand-derived vector-Jacobian products.

The network is autonomous by default (the time argument is accepted for API
compatibility with the Neural ODE formulation but not fed to the network),
which is what lets a model trained on t in [0, 6] extrapolate to t = 18:
the learned vector field does not depend on absolute time.

Architecture:  z -> tanh(W1 z + b1) -> W2 h + b2
All operations are batched over rows: z has shape (batch, state_dim).
"""
from __future__ import annotations

import numpy as np

PARAM_NAMES = ("W1", "b1", "W2", "b2")


class DynamicsMLP:
    """One-hidden-layer tanh MLP parameterising dz/dt = f_theta(z)."""

    def __init__(self, state_dim: int = 2, hidden_dim: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(1.0 / state_dim), (hidden_dim, state_dim)),
            "b1": np.zeros(hidden_dim),
            # Small output layer: initial dynamics are gentle, so early
            # rollouts stay bounded while gradients still flow.
            "W2": rng.normal(0.0, 0.1, (state_dim, hidden_dim)),
            "b2": np.zeros(state_dim),
        }

    # -- forward ---------------------------------------------------------
    def forward(self, z: np.ndarray):
        """Return (f(z), cache) where cache feeds `vjp`."""
        p = self.params
        pre = z @ p["W1"].T + p["b1"]          # (B, H)
        h = np.tanh(pre)                        # (B, H)
        out = h @ p["W2"].T + p["b2"]           # (B, D)
        return out, (z, h)

    def __call__(self, z: np.ndarray, t: float = 0.0) -> np.ndarray:
        return self.forward(np.atleast_2d(z))[0]

    # -- backward --------------------------------------------------------
    def vjp(self, cache, grad_out: np.ndarray):
        """Vector-Jacobian product: given dL/df, return (dL/dz, dL/dtheta).

        Hand-derived:
            out = h W2^T + b2        -> dW2 = grad_out^T h, db2 = sum(grad_out)
            dh  = grad_out W2
            dpre = dh * (1 - h^2)    (tanh')
            dW1 = dpre^T z, db1 = sum(dpre), dz = dpre W1
        """
        z, h = cache
        p = self.params
        grads = {
            "W2": grad_out.T @ h,
            "b2": grad_out.sum(axis=0),
        }
        dh = grad_out @ p["W2"]
        dpre = dh * (1.0 - h ** 2)
        grads["W1"] = dpre.T @ z
        grads["b1"] = dpre.sum(axis=0)
        grad_z = dpre @ p["W1"]
        return grad_z, grads

    # -- parameter vector helpers (gradcheck / optimiser) ----------------
    def flat_params(self) -> np.ndarray:
        return np.concatenate([self.params[k].ravel() for k in PARAM_NAMES])

    def set_flat_params(self, vec: np.ndarray) -> None:
        offset = 0
        for k in PARAM_NAMES:
            shape = self.params[k].shape
            size = int(np.prod(shape))
            self.params[k] = vec[offset:offset + size].reshape(shape).copy()
            offset += size

    @staticmethod
    def flat_grads(grads: dict) -> np.ndarray:
        return np.concatenate([grads[k].ravel() for k in PARAM_NAMES])

    def zero_grads(self) -> dict:
        return {k: np.zeros_like(v) for k, v in self.params.items()}
