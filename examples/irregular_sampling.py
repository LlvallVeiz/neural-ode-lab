"""Query the trained Neural ODE at random, irregular times -- no retraining.

Usage:  PYTHONPATH=src python3 examples/irregular_sampling.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neural_ode import irregular_sampling_demo, run_experiment

if __name__ == "__main__":
    result = run_experiment()
    demo = irregular_sampling_demo(result["node"])
    print(f"irregular grid: {demo['n_points']} time points in [0, 6], "
          f"gaps 0.02-0.35")
    print(f"RMSE vs reference solution at those exact times: {demo['rmse']:.4f}")
    print("A fixed-step ResNet cannot answer at these times at all without")
    print("interpolation; the ODE solver just takes uneven steps.")
