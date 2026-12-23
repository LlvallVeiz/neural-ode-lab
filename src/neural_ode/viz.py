"""Preview figure built entirely from a real training run."""
from __future__ import annotations

import numpy as np

from .metrics import rmse_by_time


def make_preview_figure(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, node, resnet = result["data"], result["node"], result["resnet"]
    m = result["metrics"]
    ts_extra, z0_test = data["ts_extra"], data["z0_test"]
    true_extra = data["y_test_extra"]
    pred_extra = node.rollout(z0_test, ts_extra)
    resnet_ts = ts_extra[::10]
    resnet_pred = resnet.rollout(z0_test, resnet_ts)
    train_end = data["ts_train"][-1]
    split = int(np.searchsorted(ts_extra, train_end))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(
        "Neural ODE (RK4, manual backprop) vs discrete ResNet (Euler)\n"
        f"extrapolation RMSE t>6: Neural ODE {m['node_extrapolation_rmse']:.4f} "
        f"vs ResNet {m['resnet_extrapolation_rmse']:.4f}",
        fontsize=12, fontweight="bold")

    ax = axes[0, 0]
    for i in range(4):
        ax.plot(true_extra[i, :, 0], true_extra[i, :, 1], color="0.75", lw=1.2)
        ax.plot(pred_extra[i, :split + 1, 0], pred_extra[i, :split + 1, 1],
                color="#2563eb", lw=1.4)
        ax.plot(pred_extra[i, split:, 0], pred_extra[i, split:, 1],
                color="#ea580c", lw=1.4, ls="--")
    ax.plot([], [], color="0.6", label=f"true (t 0-{ts_extra[-1]:.0f})")
    ax.plot([], [], color="#2563eb", label="learned, train window t<=6")
    ax.plot([], [], color="#ea580c", ls="--", label="learned, extrapolation t>6")
    ax.set_xlabel("x"); ax.set_ylabel("v")
    ax.set_title("Phase plane: held-out trajectories")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.axvspan(train_end, ts_extra[-1], color="#fff7ed")
    ax.plot(ts_extra, true_extra[0, :, 0], color="0.35", lw=1.6, label="true x(t)")
    ax.plot(ts_extra, pred_extra[0, :, 0], color="#2563eb", lw=1.4,
            label="Neural ODE")
    ax.plot(resnet_ts, resnet_pred[0, :, 0], "o-", color="#dc2626", ms=3,
            lw=1.0, label="ResNet (Euler h=1)")
    ax.axvline(train_end, color="0.5", ls=":")
    ax.text(train_end + 0.15, ax.get_ylim()[1] * 0.85, "extrapolation", fontsize=8)
    ax.set_xlabel("t"); ax.set_ylabel("x")
    ax.set_title("One trajectory, rolled out to t=18")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.semilogy(result["node_history"], color="#2563eb",
                label=f"Neural ODE (final {m['node_final_loss']:.2e})")
    ax.semilogy(result["resnet_history"], color="#dc2626",
                label=f"ResNet (final {m['resnet_final_loss']:.2e})")
    ax.set_xlabel("epoch"); ax.set_ylabel("trajectory MSE (train)")
    ax.set_title("Training loss: both fit the training grid")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    ax.axvspan(train_end, ts_extra[-1], color="#fff7ed")
    ax.plot(ts_extra, rmse_by_time(pred_extra, true_extra),
            color="#2563eb", lw=1.5, label="Neural ODE")
    ax.plot(resnet_ts, rmse_by_time(resnet_pred, true_extra[:, ::10]),
            "o-", color="#dc2626", ms=3, lw=1.0, label="ResNet")
    ax.axvline(train_end, color="0.5", ls=":")
    ax.set_xlabel("t"); ax.set_ylabel("RMSE over 16 held-out trajectories")
    ax.set_title("Error vs time: only the ODE extrapolates cleanly")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
