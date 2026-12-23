"""Regenerate assets/preview.png from a real, seeded training run.

Usage:  PYTHONPATH=src python3 tools/make_preview.py
Prints the exact metrics quoted in the README as JSON.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neural_ode import irregular_sampling_demo, run_experiment  # noqa: E402
from neural_ode.viz import make_preview_figure  # noqa: E402


def main():
    result = run_experiment()
    out = os.path.join(os.path.dirname(__file__), "..", "assets", "preview.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    make_preview_figure(result, out)
    metrics = dict(result["metrics"])
    irr = irregular_sampling_demo(result["node"])
    metrics["irregular_sampling_rmse"] = irr["rmse"]
    metrics["irregular_sampling_points"] = irr["n_points"]
    print(json.dumps(metrics, indent=2))
    print(f"wrote {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
