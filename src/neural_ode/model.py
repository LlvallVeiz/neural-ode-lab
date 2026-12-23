"""Neural ODE model: rollout, discretize-then-optimize training.

Training unrolls the solver (RK4 or Euler) over the observation grid and
backpropagates the trajectory MSE through every solver step with the exact
hand-derived gradients in solvers.py. This is the discretize-then-optimize
approach; docs/DESIGN.md contrasts it with Chen et al.'s adjoint method
(optimize-then-discretize), which trades exactness for O(1) memory.
"""
from __future__ import annotations

import numpy as np

from .dynamics import DynamicsMLP, PARAM_NAMES
from .solvers import DIFF_STEPPERS, NFE_PER_STEP


class NeuralODE:
    def __init__(self, hidden_dim=32, method="rk4", seed=0):
        if method not in DIFF_STEPPERS:
            raise ValueError(f"unknown method {method!r}")
        self.dynamics = DynamicsMLP(state_dim=2, hidden_dim=hidden_dim, seed=seed)
        self.method = method

    # -- inference -------------------------------------------------------
    def rollout(self, z0_batch, ts):
        """Predict states at times ts. z0_batch: (B, 2) -> (B, len(ts), 2).

        `ts` may be irregularly spaced: each interval is one solver step of
        size ts[i+1] - ts[i]. This is the property a fixed-step ResNet
        baseline does not have.
        """
        step_fn, _ = DIFF_STEPPERS[self.method]
        z = np.array(z0_batch, dtype=float)
        out = [z.copy()]
        for i in range(len(ts) - 1):
            z, _ = step_fn(self.dynamics, z, ts[i + 1] - ts[i])
            out.append(z.copy())
        return np.stack(out, axis=1)

    def nfe(self, n_steps: int) -> int:
        """Function evaluations for a rollout of n_steps solver steps."""
        return NFE_PER_STEP[self.method] * n_steps

    # -- loss + exact gradient -------------------------------------------
    def loss_and_grad(self, z0_batch, ts, targets):
        """MSE over all t > t0, plus exact gradient wrt all parameters."""
        step_fn, backward_fn = DIFF_STEPPERS[self.method]
        z = np.array(z0_batch, dtype=float)
        states = [z]
        caches = []
        for i in range(len(ts) - 1):
            z, cache = step_fn(self.dynamics, z, ts[i + 1] - ts[i])
            states.append(z)
            caches.append(cache)
        pred = np.stack(states, axis=1)                    # (B, T, D)
        diff = pred[:, 1:] - targets[:, 1:]
        loss = float(np.mean(diff ** 2))

        # dL/dpred, then walk the unrolled solver backwards.
        grad_pred = np.zeros_like(pred)
        grad_pred[:, 1:] = 2.0 * diff / diff.size
        grads = self.dynamics.zero_grads()
        grad_z = np.zeros_like(z)
        for i in reversed(range(len(ts) - 1)):
            grad_z = grad_z + grad_pred[:, i + 1]
            grad_z = backward_fn(
                self.dynamics, caches[i], ts[i + 1] - ts[i], grad_z, grads
            )
        return loss, grads

    # -- training (Adam, from scratch) ------------------------------------
    def fit(self, z0_batch, ts, targets, epochs=800, lr=0.01,
            grad_clip=10.0, log_every=0):
        m = {k: np.zeros_like(v) for k, v in self.dynamics.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.dynamics.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        history = []
        for epoch in range(1, epochs + 1):
            loss, grads = self.loss_and_grad(z0_batch, ts, targets)
            history.append(loss)
            norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
            if norm > grad_clip:
                grads = {k: g * grad_clip / norm for k, g in grads.items()}
            for k in PARAM_NAMES:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
                m_hat = m[k] / (1 - beta1 ** epoch)
                v_hat = v[k] / (1 - beta2 ** epoch)
                self.dynamics.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            if log_every and epoch % log_every == 0:
                print(f"epoch {epoch:4d}  loss {loss:.6f}")
        return history
