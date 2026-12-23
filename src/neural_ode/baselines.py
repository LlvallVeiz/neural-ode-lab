"""Discrete ResNet baseline and the comparison experiments.

A ResNet block z_{n+1} = z_n + f_theta(z_n) is exactly one Euler step with
h = 1 baked into the weights. Training the same MLP through Euler
steps of h = 1 (the literal ResNet block) gives that discrete model: it can fit the training grid,
but its weights have absorbed the discretization error of that specific
step size, so changing the step size at test time -- or asking for states
between grid points -- breaks it. The Neural ODE, trained through RK4,
approximates the continuous vector field and stays consistent.
"""
from __future__ import annotations

import numpy as np

from .metrics import rmse
from .model import NeuralODE


def train_resnet_baseline(z0_batch, ts_coarse, targets_coarse,
                          hidden_dim=32, seed=0, epochs=800, lr=0.01):
    """Same MLP, trained through Euler steps on a coarse grid (ResNet)."""
    model = NeuralODE(hidden_dim=hidden_dim, method="euler", seed=seed)
    history = model.fit(z0_batch, ts_coarse, targets_coarse,
                        epochs=epochs, lr=lr)
    return model, history


def compare_models(node, resnet, z0_test, ts_train, true_train,
                   ts_extra, true_extra, ts_fine, true_fine, resnet_stride=10):
    """Head-to-head metrics on held-out initial conditions.

    - train-window RMSE on the training time range,
    - extrapolation RMSE beyond it,
    - step-change RMSE: both models rolled out on a finer grid than the
      ResNet was trained on (the Neural ODE is step-size consistent, the
      discrete baseline is not),
    - NFE to cover the extrapolation horizon.
    """
    def window_rmse(model, ts, true):
        return rmse(model.rollout(z0_test, ts), true)

    # Extrapolation RMSE counts only t beyond the training window, but the
    # rollout still starts at t=0 (no peeking at the true state at t=6).
    extra_mask = ts_extra > ts_train[-1] + 1e-9
    def extra_rmse(model, stride):
        pred = model.rollout(z0_test, ts_extra[::stride])
        return rmse(pred[:, extra_mask[::stride]], true_extra[:, ::stride][:, extra_mask[::stride]])

    return {
        "node_train_rmse": window_rmse(node, ts_train, true_train),
        "resnet_train_rmse": window_rmse(resnet, ts_train[::resnet_stride], true_train[:, ::resnet_stride]),
        "node_extrapolation_rmse": extra_rmse(node, 1),
        "resnet_extrapolation_rmse": extra_rmse(resnet, resnet_stride),
        "node_step_change_rmse": window_rmse(node, ts_fine, true_fine),
        "resnet_step_change_rmse": window_rmse(resnet, ts_fine, true_fine),
        "node_nfe_extrapolation": node.nfe(len(ts_extra) - 1),
        "resnet_nfe_extrapolation": resnet.nfe(len(ts_extra[::resnet_stride]) - 1),
    }
