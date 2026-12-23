"""One deterministic end-to-end experiment shared by demo, preview, tests.

Protocol
--------
* System: damped Duffing oscillator (see systems.py).
* Train: 24 trajectories, t in [0, 6], observed every 0.1.
* Neural ODE: MLP dynamics trained through RK4 steps of h = 0.1.
* ResNet baseline: same MLP trained through Euler steps of h = 1
  (every 10th observation), i.e. literal ResNet blocks z + f(z).
* Test: 16 held-out initial conditions; extrapolation to t = 18 and a
  step-change rollout at h = 0.05.
"""
from __future__ import annotations

import numpy as np

from .baselines import compare_models, train_resnet_baseline
from .metrics import rmse
from .model import NeuralODE
from .systems import damped_duffing, generate_trajectories, sample_initial_conditions

SEED = 7
EPOCHS = 900


def build_data(seed=SEED):
    ts_train = np.round(np.arange(0.0, 6.0 + 1e-9, 0.1), 10)
    ts_extra = np.round(np.arange(0.0, 18.0 + 1e-9, 0.1), 10)
    ts_fine = np.round(np.arange(0.0, 6.0 + 1e-9, 0.05), 10)
    z0_train = sample_initial_conditions(24, seed=seed)
    z0_test = sample_initial_conditions(16, seed=seed + 100)
    return {
        "ts_train": ts_train, "ts_extra": ts_extra, "ts_fine": ts_fine,
        "z0_train": z0_train, "z0_test": z0_test,
        "y_train": generate_trajectories(damped_duffing, z0_train, ts_train),
        "y_test_train": generate_trajectories(damped_duffing, z0_test, ts_train),
        "y_test_extra": generate_trajectories(damped_duffing, z0_test, ts_extra),
        "y_test_fine": generate_trajectories(damped_duffing, z0_test, ts_fine),
    }


def run_experiment(seed=SEED, epochs=EPOCHS, data=None):
    data = data or build_data(seed)
    node = NeuralODE(hidden_dim=32, method="rk4", seed=seed)
    node_history = node.fit(data["z0_train"], data["ts_train"], data["y_train"],
                            epochs=epochs, lr=0.01)
    resnet, resnet_history = train_resnet_baseline(
        data["z0_train"], data["ts_train"][::10], data["y_train"][:, ::10],
        seed=seed, epochs=epochs, lr=0.01)
    metrics = compare_models(
        node, resnet, data["z0_test"],
        data["ts_train"], data["y_test_train"],
        data["ts_extra"], data["y_test_extra"],
        data["ts_fine"], data["y_test_fine"])
    metrics["node_initial_loss"] = node_history[0]
    metrics["node_final_loss"] = node_history[-1]
    metrics["resnet_final_loss"] = resnet_history[-1]
    return {"data": data, "node": node, "resnet": resnet,
            "node_history": node_history, "resnet_history": resnet_history,
            "metrics": metrics}


def irregular_sampling_demo(node, seed=SEED):
    """Roll the trained Neural ODE out on random, irregular time grids.

    Returns RMSE against the reference solution at those exact times --
    no retraining, no interpolation: the solver just takes uneven steps.
    """
    rng = np.random.default_rng(seed + 200)
    z0 = sample_initial_conditions(16, seed=seed + 300)
    gaps = rng.uniform(0.02, 0.35, size=40)
    ts = np.concatenate([[0.0], np.cumsum(gaps)])
    ts = ts[ts <= 6.0]
    true = generate_trajectories(damped_duffing, z0, ts)
    pred = node.rollout(z0, ts)
    return {"ts": ts, "rmse": rmse(pred, true), "n_points": len(ts)}
