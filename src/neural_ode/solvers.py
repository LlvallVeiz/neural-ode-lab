"""ODE solvers from scratch: Euler and classical Runge-Kutta 4 (RK4).

Two layers:
  * generic steppers for any callable f(z, t) -> dz/dt (used for the true
    system and for solver-order tests), and
  * differentiable steppers for DynamicsMLP that also implement the exact
    reverse-mode gradient of one step (discretize-then-optimize).
"""
from __future__ import annotations

import numpy as np


class NFECounter:
    """Wrap a dynamics callable and count function evaluations (NFE)."""

    def __init__(self, f):
        self.f = f
        self.nfe = 0

    def __call__(self, z, t=0.0):
        self.nfe += 1
        return self.f(z, t)


# ----------------------------------------------------------------------
# Generic steppers (any f(z, t))
# ----------------------------------------------------------------------
def euler_step(f, z, t, h):
    return z + h * f(z, t)


def rk4_step(f, z, t, h):
    k1 = f(z, t)
    k2 = f(z + 0.5 * h * k1, t + 0.5 * h)
    k3 = f(z + 0.5 * h * k2, t + 0.5 * h)
    k4 = f(z + h * k3, t + h)
    return z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


STEPPERS = {"euler": euler_step, "rk4": rk4_step}


def integrate(f, z0, ts, method="rk4", substeps=1):
    """Integrate from ts[0] through the (possibly irregular) times `ts`.

    Each interval [ts[i], ts[i+1]] is split into `substeps` equal solver
    steps, so irregular observation times need no special casing.
    Returns states with shape (len(ts), *z0.shape).
    """
    step = STEPPERS[method]
    z = np.array(z0, dtype=float)
    out = [z.copy()]
    for i in range(len(ts) - 1):
        h = (ts[i + 1] - ts[i]) / substeps
        t = ts[i]
        for _ in range(substeps):
            z = step(f, z, t, h)
            t += h
        out.append(z.copy())
    return np.array(out)


# ----------------------------------------------------------------------
# Differentiable steppers for DynamicsMLP (batched, z: (B, D))
# ----------------------------------------------------------------------
def euler_step_diff(dyn, z, h):
    k1, cache = dyn.forward(z)
    return z + h * k1, (cache,)


def euler_step_backward(dyn, caches, h, grad_next, grads_acc):
    """Given dL/dz_next, return dL/dz and accumulate dL/dtheta in place."""
    (cache,) = caches
    grad_z = grad_next.copy()
    grad_k1 = h * grad_next
    ga, g = dyn.vjp(cache, grad_k1)
    grad_z += ga
    for k in grads_acc:
        grads_acc[k] += g[k]
    return grad_z


def rk4_step_diff(dyn, z, h):
    k1, c1 = dyn.forward(z)
    k2, c2 = dyn.forward(z + 0.5 * h * k1)
    k3, c3 = dyn.forward(z + 0.5 * h * k2)
    k4, c4 = dyn.forward(z + h * k3)
    z_next = z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return z_next, (c1, c2, c3, c4)


def rk4_step_backward(dyn, caches, h, grad_next, grads_acc):
    """Exact reverse-mode gradient through one RK4 step.

    Forward graph:
        k1 = f(z);  k2 = f(z + h/2 k1);  k3 = f(z + h/2 k2);  k4 = f(z + h k3)
        z' = z + h/6 (k1 + 2 k2 + 2 k3 + k4)
    Walking it backwards, each stage's input gradient splits between the
    direct `z` path and the previous stage's k. Parameter gradients from
    all four stages accumulate into `grads_acc`.
    """
    c1, c2, c3, c4 = caches
    grad_z = grad_next.copy()
    grad_k1 = (h / 6.0) * grad_next
    grad_k2 = (h / 3.0) * grad_next
    grad_k3 = (h / 3.0) * grad_next
    grad_k4 = (h / 6.0) * grad_next

    # k4 = f(z + h k3)
    ga, g = dyn.vjp(c4, grad_k4)
    grad_z += ga
    grad_k3 = grad_k3 + h * ga
    for k in grads_acc:
        grads_acc[k] += g[k]
    # k3 = f(z + h/2 k2)
    ga, g = dyn.vjp(c3, grad_k3)
    grad_z += ga
    grad_k2 = grad_k2 + 0.5 * h * ga
    for k in grads_acc:
        grads_acc[k] += g[k]
    # k2 = f(z + h/2 k1)
    ga, g = dyn.vjp(c2, grad_k2)
    grad_z += ga
    grad_k1 = grad_k1 + 0.5 * h * ga
    for k in grads_acc:
        grads_acc[k] += g[k]
    # k1 = f(z)
    ga, g = dyn.vjp(c1, grad_k1)
    grad_z += ga
    for k in grads_acc:
        grads_acc[k] += g[k]
    return grad_z


DIFF_STEPPERS = {
    "euler": (euler_step_diff, euler_step_backward),
    "rk4": (rk4_step_diff, rk4_step_backward),
}
NFE_PER_STEP = {"euler": 1, "rk4": 4}
