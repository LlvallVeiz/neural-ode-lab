"""Trajectory error metrics."""
from __future__ import annotations

import numpy as np


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def rmse_by_time(pred, true) -> np.ndarray:
    """RMSE across batch and state dims at each time index.

    pred/true shape: (batch, time, state_dim) -> (time,)
    """
    return np.sqrt(np.mean((pred - true) ** 2, axis=(0, 2)))
