"""Train a Neural ODE on damped-Duffing trajectories and report metrics.

Usage:  PYTHONPATH=src python3 examples/train_oscillator.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neural_ode import run_experiment

if __name__ == "__main__":
    m = run_experiment()["metrics"]
    print("Neural ODE (MLP dynamics + RK4, manual backprop through the solver)")
    print(f"  train loss        {m['node_initial_loss']:.4f} -> {m['node_final_loss']:.6f}")
    print(f"  held-out RMSE t<=6   {m['node_train_rmse']:.4f}")
    print(f"  extrapolation RMSE t in (6,18]  {m['node_extrapolation_rmse']:.4f}")
    print(f"  NFE for t 0->18 rollout         {m['node_nfe_extrapolation']}")
