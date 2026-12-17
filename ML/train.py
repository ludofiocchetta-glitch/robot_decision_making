import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from dataset import DEFAULT_NPZ_PATH, create_dataloaders

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "checkpoints"
RESULTS_DIR = BASE_DIR / "results"

BEST_COLOR = "#4900bf"
BASE_COLOR = "#65b1e8"
EXTRA_COLORS = ["#1a547d", "#187318", "#9467bd", "#8c564b", "#17cfad", "#860a61"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Activation not supported: {name}")


class PushMLP(nn.Module):
    """Regression MLP: state (6) -> wheel velocities (2)."""

    def __init__(
        self,
        input_dim: int = 6,
        output_dim: int = 2,
        hidden_dims: tuple[int, ...] = (128, 128),
        activation: str = "relu",
        dropout: float = 0.0
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(get_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        # linear output layer (clipping to [-5, 5] is applied in PushController)
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion: nn.Module, device: torch.device) -> dict:
    model.eval()
    total_mse = 0.0
    total_abs = 0.0
    total_samples = 0
    total_elems = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        preds = model(xb)

        bs = xb.size(0)
        total_mse += criterion(preds, yb).item() * bs
        total_abs += torch.abs(preds - yb).sum().item()
        total_samples += bs
        total_elems += yb.numel()

    mse = total_mse / total_samples
    rmse = float(np.sqrt(mse))
    mae = total_abs / total_elems
    return {"mse": float(mse), "rmse": rmse, "mae": float(mae)}


@torch.no_grad()
def predict_loader(
    model: nn.Module, loader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds_list = []
    targets_list = []

    for xb, yb in loader:
        xb = xb.to(device)
        preds_list.append(model(xb).cpu())
        targets_list.append(yb.cpu())

    preds = torch.cat(preds_list, dim=0).numpy()
    targets = torch.cat(targets_list, dim=0).numpy()
    return preds, targets


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def compute_diagnostics(preds: np.ndarray, targets: np.ndarray) -> dict:
    residuals = preds - targets
    abs_err = np.abs(residuals).ravel()
    return {
        "r2_left": r2_score_np(targets[:, 0], preds[:, 0]),
        "r2_right": r2_score_np(targets[:, 1], preds[:, 1]),
        "mean_residual": float(np.mean(residuals)),
        "std_residual": float(np.std(residuals)),
        "p95_abs_err": float(np.percentile(abs_err, 95)),
        "p99_abs_err": float(np.percentile(abs_err, 99)),
        "max_abs_err": float(np.max(abs_err))
    }


def train_one_config(
    config: dict,
    train_loader,
    val_loader,
    device: torch.device,
    seed: int = 42
):
    set_seed(seed)

    model = PushMLP(
        input_dim=6,
        output_dim=2,
        hidden_dims=tuple(config["hidden_dims"]),
        activation=config["activation"],
        dropout=config["dropout"]
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val = {"mse": float("inf"), "rmse": float("inf"), "mae": float("inf")}
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0
    history = {"train_mse": [], "val_mse": [], "val_mae": [], "lr": []}

    t0 = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_mse_sum = 0.0
        n_train = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            bs = xb.size(0)
            train_mse_sum += loss.item() * bs
            n_train += bs

        train_mse = train_mse_sum / n_train
        val_metrics = evaluate(model, val_loader, criterion, device)
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_metrics["mse"])

        history["train_mse"].append(float(train_mse))
        history["val_mse"].append(val_metrics["mse"])
        history["val_mae"].append(val_metrics["mae"])
        history["lr"].append(lr_now)

        if val_metrics["mse"] < best_val["mse"] - 1e-6:
            best_val = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"  Ep {epoch:02d}/{config['epochs']} | "
                f"train_mse={train_mse:.4f} | val_mse={val_metrics['mse']:.4f} | "
                f"val_mae={val_metrics['mae']:.4f} | lr={lr_now:.1e}"
            )

        if epochs_no_improve >= config["patience"]:
            print(f"Early stopping at epoch {epoch} (best={best_epoch})")
            break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    # eval-mode train metrics (unaffected by dropout) to inspect the real generalization gap
    train_eval_metrics = evaluate(model, train_loader, criterion, device)

    result = {
        "name": config["name"],
        "config": config,
        "params": count_parameters(model),
        "best_epoch": int(best_epoch),
        "epochs_trained": len(history["train_mse"]),
        "train_time_sec": round(train_time, 2),
        "train_eval_mse": train_eval_metrics["mse"],
        "train_eval_rmse": train_eval_metrics["rmse"],
        "val_mse": best_val["mse"],
        "val_rmse": best_val["rmse"],
        "val_mae": best_val["mae"],
        "history": history
    }
    return model, best_state, history, result


# ----------------------------- PLOTTING ---------------------------------

def _draw_bars(ax, items: list[dict], best_name: str, title: str):
    names = [r["name"] for r in items]
    vals = [r["val_rmse"] for r in items]
    colors = [BEST_COLOR if n == best_name else BASE_COLOR for n in names]
    bars = ax.bar(names, vals, color=colors)
    ax.set_title(title)
    ax.set_ylabel("Validation RMSE (rad/s)")
    ax.tick_params(axis="x", rotation=25)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, max(vals) * 1.22)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8
        )


def save_comparison_plot(results: list[dict], best_name: str, out_path: Path):
    """Two-panel bar chart: all configurations (left) and MLP-only zoom (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    _draw_bars(ax1, results, best_name, "All Configurations (Validation RMSE)")
    mlp_only = [r for r in results if len(r["config"]["hidden_dims"]) > 0]
    _draw_bars(ax2, mlp_only, best_name, "Zoom: MLPs Only (blue = best)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_loss_plot(
    history: dict,
    best_epoch: int,
    test_mse: float,
    title: str,
    out_path: Path,
):
    """Two-panel loss plot: full log-scale curve + linear zoom on late epochs."""
    train_mse = np.maximum(np.asarray(history["train_mse"]), 1e-12)
    val_mse = np.maximum(np.asarray(history["val_mse"]), 1e-12)
    epochs = np.arange(1, len(train_mse) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    # Left: full trajectory on log scale
    ax1.semilogy(epochs, train_mse, label="Train MSE", linewidth=1.8)
    ax1.semilogy(epochs, val_mse, label="Validation MSE", linewidth=1.8)
    ax1.axvline(
        best_epoch, color="gray", linestyle="--", linewidth=1.2,
        label=f"Best epoch ({best_epoch})",
    )
    ax1.axhline(
        test_mse, color= "#187318", linestyle=":", linewidth=1.6,
        label=f"Test MSE ({test_mse:.4f})",
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE (rad²/s²) — log scale")
    ax1.set_title(f"{title} (Log Scale)")
    ax1.legend(fontsize=8)
    ax1.grid(True, which="both", alpha=0.3)

    # Right: linear zoom on final ~80% of epochs
    zoom_start = len(epochs) // 5 if len(epochs) >= 10 else 0
    z_ep = epochs[zoom_start:]
    ax2.plot(z_ep, train_mse[zoom_start:], label="Train MSE", linewidth=1.8)
    ax2.plot(z_ep, val_mse[zoom_start:], label="Validation MSE", linewidth=1.8)
    if best_epoch >= z_ep[0]:
        ax2.axvline(
            best_epoch, color="gray", linestyle="--", linewidth=1.2,
            label=f"Best epoch ({best_epoch})",
        )
    ax2.axhline(
        test_mse, color= "#187318", linestyle=":", linewidth=1.6,
        label=f"Test MSE ({test_mse:.4f})",
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE (rad²/s²)")
    ax2.set_title(f"Zoom: Epochs {z_ep[0]}–{z_ep[-1]}")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_all_val_curves_plot(results: list[dict], best_name: str, out_path: Path):
    """Log-scale Validation MSE curves comparing all configurations together."""
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    color_idx = 0

    for r in results:
        name = r["name"]
        val_mse = np.maximum(np.asarray(r["history"]["val_mse"]), 1e-12)
        ep = np.arange(1, len(val_mse) + 1)

        if len(r["config"]["hidden_dims"]) == 0:
            ax.semilogy(
                ep, val_mse, label=name, linestyle="--",
                color="gray", alpha=0.85, linewidth=1.6,
            )
        elif name == best_name:
            ax.semilogy(
                ep, val_mse, label=f"{name} (best)",
                color=BEST_COLOR, linewidth=2.6, zorder=5,
            )
        else:
            color = EXTRA_COLORS[color_idx % len(EXTRA_COLORS)]
            color_idx += 1
            ax.semilogy(
                ep, val_mse, label=name, color=color, linewidth=1.7, alpha=0.9
            )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE (rad²/s²) — log scale")
    ax.set_title("Validation MSE Across All Configurations")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_efficiency_tradeoff_plot(results: list[dict], best_name: str, out_path: Path):
    """MLPs only: Validation RMSE vs parameter count (log X) and vs training time."""
    mlps = [r for r in results if len(r["config"]["hidden_dims"]) > 0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    for r in mlps:
        is_best = r["name"] == best_name
        color = BEST_COLOR if is_best else BASE_COLOR
        marker = "*" if is_best else "o"
        size = 190 if is_best else 75

        ax1.scatter(r["params"], r["val_rmse"], color=color, marker=marker, s=size, zorder=4)
        ax1.annotate(
            r["name"],
            (r["params"], r["val_rmse"]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )

        ax2.scatter(r["train_time_sec"], r["val_rmse"], color=color, marker=marker, s=size, zorder=4)
        ax2.annotate(
            r["name"],
            (r["train_time_sec"], r["val_rmse"]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8
        )

    params_vals = [r["params"] for r in mlps]
    ax1.set_xscale("log")
    ax1.set_xlim(min(params_vals) * 0.7, max(params_vals) * 3.0)
    ax1.margins(y=0.18)
    ax1.set_xlabel("Trainable Parameters (log scale)")
    ax1.set_ylabel("Validation RMSE (rad/s)")
    ax1.set_title("Validation RMSE vs Model Capacity (MLPs only)")
    ax1.grid(True, which="both", alpha=0.3)

    times = [r["train_time_sec"] for r in mlps]
    t_span = max(max(times) - min(times), 1.0)
    ax2.set_xlim(min(times) - t_span * 0.15, max(times) + t_span * 0.65)
    ax2.margins(y=0.18)
    ax2.set_xlabel("Training Time (s)")
    ax2.set_ylabel("Validation RMSE (rad/s)")
    ax2.set_title("Validation RMSE vs Training Time (MLPs only)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_test_diagnostics_plot(
    preds: np.ndarray,
    targets: np.ndarray,
    diag: dict,
    model_name: str,
    out_path: Path
):
    """2x2 test diagnostics: Pred vs True (left/right), log residual hist, error CDF."""
    residuals = preds - targets
    abs_l = np.abs(residuals[:, 0])
    abs_r = np.abs(residuals[:, 1])

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0))

    # Top row: Predicted vs Ground Truth
    for ax, idx, label, r2_key in [
        (axes[0, 0], 0, r"Left wheel $\omega_l$", "r2_left"),
        (axes[0, 1], 1, r"Right wheel $\omega_r$", "r2_right"),
    ]:
        yt = targets[:, idx]
        yp = preds[:, idx]
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        ax.scatter(yt, yp, s=4, alpha=0.22, rasterized=True)
        ax.plot([-5, 5], [-5, 5], "r--", linewidth=1.4, label="Ideal ($y = x$)")
        for lim in (-5, 5):
            ax.axvline(lim, color="gray", linestyle=":", linewidth=1.0)
            ax.axhline(lim, color="gray", linestyle=":", linewidth=1.0)
        ax.set_xlim(-5.5, 5.5)
        ax.set_ylim(-5.5, 5.5)
        ax.set_xlabel("Ground truth (rad/s)")
        ax.set_ylabel("Predicted (rad/s)")
        ax.set_title(f"{label} — $R^2$={diag[r2_key]:.4f}, RMSE={rmse:.4f} rad/s")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

    # Bottom-left: Residuals histogram (log Y to expose outlier tails)
    ax_h = axes[1, 0]
    bins = np.linspace(float(np.min(residuals)), float(np.max(residuals)), 81)
    ax_h.hist(residuals[:, 0], bins=bins, alpha=0.55, label=r"$\omega_l$ residual")
    ax_h.hist(residuals[:, 1], bins=bins, alpha=0.55, label=r"$\omega_r$ residual")
    ax_h.set_yscale("log")
    ax_h.set_xlabel("Prediction error: pred - target (rad/s)")
    ax_h.set_ylabel("Count (log scale)")
    ax_h.set_title(
        f"Residual Distribution (mean={diag['mean_residual']:.4f}, std={diag['std_residual']:.4f})"
    )
    ax_h.legend(fontsize=8)
    ax_h.grid(True, which="both", alpha=0.3)

    # Bottom-right: Empirical CDF of absolute error
    ax_c = axes[1, 1]
    s_l = np.sort(abs_l)
    s_r = np.sort(abs_r)
    cdf_y = np.arange(1, len(s_l) + 1) / len(s_l)
    x_cap = max(diag["p99_abs_err"] * 1.6, 0.5)

    ax_c.plot(s_l, cdf_y, label=r"$|\omega_l$ error$|$", linewidth=1.8)
    ax_c.plot(s_r, cdf_y, label=r"$|\omega_r$ error$|$", linewidth=1.8)
    ax_c.axvline(
        diag["p95_abs_err"], color= "#187318", linestyle="--",
        label=f"p95 = {diag['p95_abs_err']:.3f} rad/s"
    )
    ax_c.axvline(
        diag["p99_abs_err"], color=BEST_COLOR, linestyle="--",
        label=f"p99 = {diag['p99_abs_err']:.3f} rad/s"
    )
    ax_c.set_xlim(0, x_cap)
    ax_c.set_ylim(0, 1.02)
    ax_c.set_xlabel("Absolute error (rad/s)")
    ax_c.set_ylabel("Fraction of test samples")
    ax_c.set_title(f"Absolute Error CDF (max error = {diag['max_abs_err']:.3f} rad/s)")
    ax_c.legend(fontsize=8, loc="lower right")
    ax_c.grid(True, alpha=0.3)

    fig.suptitle(f"Test Set Diagnostics — {model_name}", fontsize=13, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def load_push_policy(checkpoint_path: str | Path, device: str = "cpu"):
    """Helper to load model, mean and std passed to PushController."""
    dev = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=True)
    cfg = ckpt["config"]

    model = PushMLP(
        input_dim=6,
        output_dim=2,
        hidden_dims=tuple(cfg["hidden_dims"]),
        activation=cfg["activation"],
        dropout=cfg["dropout"]
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    model.eval()

    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)
    return model, mean, std


def main():
    seed = 42
    batch_size = 256
    only_successful_train = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Dataset: {DEFAULT_NPZ_PATH}")

    train_loader, val_loader, test_loader, stats = create_dataloaders(
        npz_path=DEFAULT_NPZ_PATH,
        batch_size=batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        only_successful_train=only_successful_train,
        seed=seed
    )

    configs = [
        # linear baseline to demonstrate the need for non-linearity
        {
            "name": "linear_baseline",
            "hidden_dims": [],
            "activation": "relu",
            "dropout": 0.0,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "epochs": 40,
            "patience": 8,
            "batch_size": batch_size
        },
        {
            "name": "mlp_64x64_relu",
            "hidden_dims": [64, 64],
            "activation": "relu",
            "dropout": 0.0,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "epochs": 50,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_128x128_relu",
            "hidden_dims": [128, 128],
            "activation": "relu",
            "dropout": 0.0,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 50,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_128x128_tanh",
            "hidden_dims": [128, 128],
            "activation": "tanh",
            "dropout": 0.0,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 50,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_256x128x64_relu_do01",
            "hidden_dims": [256, 128, 64],
            "activation": "relu",
            "dropout": 0.1,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 50,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_128x128_gelu_lr3e4",
            "hidden_dims": [128, 128],
            "activation": "gelu",
            "dropout": 0.0,
            "lr": 3e-4,
            "weight_decay": 1e-4,
            "epochs": 50,
            "patience": 10,
            "batch_size": batch_size
        }
    ]

    all_results = []
    best_overall = None  # (val_mse, result, state_dict, model, history)

    for cfg in configs:
        print(f"\n=== Training: {cfg['name']} ===")
        model, state_dict, history, res = train_one_config(
            cfg, train_loader, val_loader, device, seed=seed
        )
        print(
            f"  -> Val MSE={res['val_mse']:.4f} | RMSE={res['val_rmse']:.4f} | "
            f"MAE={res['val_mae']:.4f} | TrainEval RMSE={res['train_eval_rmse']:.4f} | "
            f"Time={res['train_time_sec']}s | Params={res['params']}"
        )
        all_results.append(res)

        if best_overall is None or res["val_mse"] < best_overall[0]:
            best_overall = (res["val_mse"], res, state_dict, model, history)

    _, best_res, best_state, best_model, best_history = best_overall

    # final evaluation on the test set done only on the winning model
    test_metrics = evaluate(best_model, test_loader, nn.MSELoss(), device)
    test_preds, test_targets = predict_loader(best_model, test_loader, device)
    test_diag = compute_diagnostics(test_preds, test_targets)

    print(f"\n=== best model: {best_res['name']} ===")
    print(
        f"Test MSE={test_metrics['mse']:.4f} | "
        f"RMSE={test_metrics['rmse']:.4f} rad/s | "
        f"MAE={test_metrics['mae']:.4f} rad/s"
    )
    print(
        f"R2(left)={test_diag['r2_left']:.4f} | R2(right)={test_diag['r2_right']:.4f} | "
        f"p95={test_diag['p95_abs_err']:.4f} | p99={test_diag['p99_abs_err']:.4f} | "
        f"max={test_diag['max_abs_err']:.4f}"
    )

    # save checkpoint
    ckpt_path = CKPT_DIR / "best_push_policy.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "config": best_res["config"],
            "mean": np.asarray(stats["mean"], dtype=np.float32).tolist(),
            "std": np.asarray(stats["std"], dtype=np.float32).tolist(),
            "val_metrics": {
                "mse": best_res["val_mse"],
                "rmse": best_res["val_rmse"],
                "mae": best_res["val_mae"]
            },
            "test_metrics": test_metrics,
            "test_diagnostics": test_diag,
            "train_time_sec": best_res["train_time_sec"],
            "best_epoch": best_res["best_epoch"],
            "only_successful_train": only_successful_train,
            "seed": seed
        },
        ckpt_path
    )

    summary = {
        "device": str(device),
        "only_successful_train": only_successful_train,
        "seed": seed,
        "best_model": best_res["name"],
        "best_test_metrics": test_metrics,
        "best_test_diagnostics": test_diag,
        "experiments": all_results
    }
    summary_path = RESULTS_DIR / "experiment_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_comparison_plot(all_results, best_res["name"], RESULTS_DIR / "model_comparison.png")
    save_loss_plot(
        best_history,
        best_res["best_epoch"],
        test_metrics["mse"],
        f"Loss Curves — {best_res['name']}",
        RESULTS_DIR / "best_training_curves.png"
    )
    save_all_val_curves_plot(all_results, best_res["name"], RESULTS_DIR / "all_val_curves_log.png")
    save_efficiency_tradeoff_plot(all_results, best_res["name"], RESULTS_DIR / "efficiency_tradeoff.png")
    save_test_diagnostics_plot(
        test_preds,
        test_targets,
        test_diag,
        best_res["name"],
        RESULTS_DIR / "test_diagnostics.png"
    )

    print(f"\nsaved:\n- {ckpt_path}\n- {summary_path}\n- plots in {RESULTS_DIR}")


if __name__ == "__main__":
    main()