"""Neural ODE from scratch: MLP dynamics + RK4 + manual backprop through the solver."""
from .baselines import compare_models, train_resnet_baseline
from .dynamics import DynamicsMLP
from .experiments import build_data, irregular_sampling_demo, run_experiment
from .metrics import mae, rmse, rmse_by_time
from .model import NeuralODE
from .solvers import NFECounter, euler_step, integrate, rk4_step
from .systems import damped_duffing, generate_trajectories, linear_spiral

__all__ = [
    "DynamicsMLP", "NeuralODE", "NFECounter", "build_data", "compare_models",
    "damped_duffing", "euler_step", "generate_trajectories",
    "irregular_sampling_demo", "integrate", "linear_spiral", "mae",
    "rk4_step", "rmse", "rmse_by_time", "run_experiment",
    "train_resnet_baseline",
]
