"""Neural ODE vs discrete ResNet (Euler) baseline, same MLP, same data.

Usage:  PYTHONPATH=src python3 examples/compare_resnet.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neural_ode import run_experiment

if __name__ == "__main__":
    m = run_experiment()["metrics"]
    rows = [
        ("held-out RMSE, train window", m["node_train_rmse"], m["resnet_train_rmse"]),
        ("extrapolation RMSE, t in (6,18]", m["node_extrapolation_rmse"], m["resnet_extrapolation_rmse"]),
        ("step-change RMSE (h=0.05 rollout)", m["node_step_change_rmse"], m["resnet_step_change_rmse"]),
    ]
    print(f"{'metric':38s} {'Neural ODE':>12s} {'ResNet':>12s}")
    for name, a, b in rows:
        print(f"{name:38s} {a:12.4f} {b:12.4f}")
    print(f"{'NFE, t 0->18 rollout':38s} {m['node_nfe_extrapolation']:12d} {m['resnet_nfe_extrapolation']:12d}")
    print("\nBoth fit the training grid; only the continuous model extrapolates")
    print("and tolerates a step-size change. The price is more function evals.")
