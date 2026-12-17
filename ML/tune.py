import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from dataset import DEFAULT_NPZ_PATH, create_dataloaders
from train import (
    CKPT_DIR,
    RESULTS_DIR,
    PushMLP,
    compute_diagnostics,
    count_parameters,
    set_seed
)

TUNE_RESULTS_DIR = RESULTS_DIR / "tuning"
BEST_COLOR = "#4900bf"
BASE_COLOR = "#65b1e8"
CURVE_COLORS = ["#1a547d", "#187318", "#9467bd", "#8c564b", "#17cfad", "#860a61"]



def format_lr(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def loader_to_tensors(loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Preload a DataLoader into contiguous float32 tensors on target device."""
    xs, ys = [], []
    for xb, yb in loader:
        xs.append(xb)
        ys.append(yb)
    X = torch.cat(xs, dim=0).to(device=device, dtype=torch.float32)
    y = torch.cat(ys, dim=0).to(device=device, dtype=torch.float32)
    return X, y


@torch.no_grad()
def evaluate_tensors(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 4096
) -> dict:
    model.eval()
    sq_err_sum = 0.0
    abs_err_sum = 0.0
    total_elems = 0
    n = X.size(0)

    for start in range(0, n, batch_size):
        xb = X[start : start + batch_size]
        yb = y[start : start + batch_size]
        diff = model(xb) - yb
        sq_err_sum += torch.sum(diff * diff).item()
        abs_err_sum += torch.sum(torch.abs(diff)).item()
        total_elems += yb.numel()

    mse = sq_err_sum / total_elems
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(abs_err_sum / total_elems),
    }


@torch.no_grad()
def predict_tensors(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 4096
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds_list = []
    n = X.size(0)
    for start in range(0, n, batch_size):
        preds_list.append(model(X[start : start + batch_size]).cpu())
    preds = torch.cat(preds_list, dim=0).numpy()
    targets = y.cpu().numpy()
    return preds, targets


def config_key(cfg: dict) -> tuple:
    return (
        tuple(cfg["hidden_dims"]),
        cfg["activation"].lower(),
        float(cfg["lr"]),
        int(cfg["batch_size"]),
        cfg["scheduler"].lower(),
        float(cfg["weight_decay"]),
        float(cfg["dropout"]),
        int(cfg["epochs"]),
        int(cfg["patience"])
    )


def train_one_tuned_config(
    config: dict,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
    seed: int = 42,
    verbose: bool = True
):
    set_seed(seed)

    model = PushMLP(
        input_dim=6,
        output_dim=2,
        hidden_dims=tuple(config["hidden_dims"]),
        activation=config["activation"],
        dropout=float(config["dropout"])
    ).to(device)

    criterion = nn.MSELoss()
    lr = float(config["lr"])
    epochs = int(config["epochs"])
    bs = int(config["batch_size"])
    scheduler_name = config["scheduler"].lower()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=float(config["weight_decay"])
    )

    if scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=6
        )
    elif scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=lr * 1e-2
        )
    else:
        raise ValueError(f"Scheduler not supported: {scheduler_name}")

    best_val = {"mse": float("inf"), "rmse": float("inf"), "mae": float("inf")}
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0
    history = {"train_mse": [], "val_mse": [], "val_mae": [], "lr": []}

    n_train = X_train.size(0)
    total_train_elems = y_train.numel()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        train_mse_sum = 0.0

        for start in range(0, n_train, bs):
            idx = perm[start : start + bs]
            xb = X_train[idx]
            yb = y_train[idx]

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            train_mse_sum += loss.item() * yb.numel()

        train_mse = train_mse_sum / total_train_elems
        val_metrics = evaluate_tensors(model, X_val, y_val)
        lr_now = float(optimizer.param_groups[0]["lr"])

        if scheduler_name == "plateau":
            scheduler.step(val_metrics["mse"])
        else:
            scheduler.step()

        history["train_mse"].append(float(train_mse))
        history["val_mse"].append(val_metrics["mse"])
        history["val_mae"].append(val_metrics["mae"])
        history["lr"].append(lr_now)

        if val_metrics["mse"] < best_val["mse"] - 1e-7:
            best_val = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch == 1 or epoch % 30 == 0):
            print(
                f"  Ep {epoch:03d}/{epochs} | train_mse={train_mse:.5f} | "
                f"val_mse={val_metrics['mse']:.5f} | val_mae={val_metrics['mae']:.4f} | "
                f"lr={lr_now:.1e}"
            )

        if epochs_no_improve >= int(config["patience"]):
            if verbose:
                print(f"  Early stopping at epoch {epoch} (best={best_epoch})")
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    train_eval_metrics = evaluate_tensors(model, X_train, y_train)

    result = {
        "name": config["name"],
        "stage": config["stage"],
        "seed": int(seed),
        "config": {
            "name": config["name"],
            "hidden_dims": [int(h) for h in config["hidden_dims"]],
            "activation": config["activation"].lower(),
            "dropout": float(config["dropout"]),
            "lr": float(config["lr"]),
            "weight_decay": float(config["weight_decay"]),
            "epochs": int(epochs),
            "patience": int(config["patience"]),
            "batch_size": int(bs),
            "scheduler": scheduler_name
        },
        "params": int(count_parameters(model)),
        "best_epoch": int(best_epoch),
        "epochs_trained": len(history["train_mse"]),
        "train_time_sec": round(train_time, 2),
        "train_eval_mse": train_eval_metrics["mse"],
        "train_eval_rmse": train_eval_metrics["rmse"],
        "val_mse": best_val["mse"],
        "val_rmse": best_val["rmse"],
        "val_mae": best_val["mae"],
        "val_mse_last5_mean": float(np.mean(history["val_mse"][-5:])),
        "history": history
    }
    return model, best_state, history, result


# ----------------------------- PLOTTING ---------------------------------

def save_grid_heatmap(
    lrs: list[float],
    batch_sizes: list[int],
    grid_rmse: np.ndarray,
    title: str,
    out_path: Path
):
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    im = ax.imshow(grid_rmse, cmap="viridis_r", aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Validation RMSE (rad/s)")

    ax.set_xticks(range(len(batch_sizes)))
    ax.set_xticklabels([str(b) for b in batch_sizes])
    ax.set_yticks(range(len(lrs)))
    ax.set_yticklabels([format_lr(lr) for lr in lrs])
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Initial learning rate")
    ax.set_title(title)

    vmin, vmax = float(np.min(grid_rmse)), float(np.max(grid_rmse))
    best_i, best_j = np.unravel_index(np.argmin(grid_rmse), grid_rmse.shape)

    for i in range(len(lrs)):
        for j in range(len(batch_sizes)):
            val = float(grid_rmse[i, j])
            norm = (val - vmin) / (vmax - vmin + 1e-12)
            txt_color = "black" if norm < 0.55 else "white"
            weight = "bold" if (i, j) == (best_i, best_j) else "normal"
            ax.text(
                j, i, f"{val:.4f}",
                ha="center", va="center",
                color=txt_color, fontweight=weight, fontsize=10,
            )

    rect = patches.Rectangle(
        (best_j - 0.5, best_i - 0.5), 1, 1,
        linewidth=2.8, edgecolor=BEST_COLOR, facecolor="none",
    )
    ax.add_patch(rect)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_scheduler_activation_plot(
    stage2_results: list[dict],
    best_name: str,
    out_path: Path,
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))

    labels = [
        f"{r['config']['activation'].upper()}\n{r['config']['scheduler']}"
        for r in stage2_results
    ]
    vals = [r["val_rmse"] for r in stage2_results]
    colors = [BEST_COLOR if r["name"] == best_name else BASE_COLOR for r in stage2_results]
    bars = ax1.bar(labels, vals, color=colors)
    ax1.set_ylabel("Validation RMSE (rad/s)")
    ax1.set_title("Activation x Scheduler (best lr & batch size)")
    ax1.set_ylim(0, max(vals) * 1.24)
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, v,
            f"{v:.4f}", ha="center", va="bottom", fontsize=9,
        )

    for idx, r in enumerate(stage2_results):
        val_mse = np.maximum(np.asarray(r["history"]["val_mse"]), 1e-12)
        ep = np.arange(1, len(val_mse) + 1)
        is_best = r["name"] == best_name
        label = f"{r['config']['activation'].upper()} + {r['config']['scheduler']}"
        if is_best:
            label += " (best)"
        ax2.semilogy(
            ep, val_mse,
            label=label,
            color=CURVE_COLORS[idx % len(CURVE_COLORS)],
            linewidth=2.4 if is_best else 1.5,
            alpha=1.0 if is_best else 0.85
        )

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation MSE (rad²/s²) — log scale")
    ax2.set_title("Validation Convergence: Activation x Scheduler")
    ax2.legend(fontsize=8)
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_regularization_plot(
    reg_results: list[dict],
    best_name: str,
    out_path: Path
):
    labels = [
        f"wd={0 if r['config']['weight_decay'] == 0 else format_lr(r['config']['weight_decay'])}\n"
        f"do={r['config']['dropout']}"
        for r in reg_results
    ]
    train_vals = [r["train_eval_rmse"] for r in reg_results]
    val_vals = [r["val_rmse"] for r in reg_results]
    val_colors = [BEST_COLOR if r["name"] == best_name else BASE_COLOR for r in reg_results]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    b_tr = ax.bar(x - w / 2, train_vals, width=w, color="#9ecae1", label="Train (eval mode)")
    b_va = ax.bar(x + w / 2, val_vals, width=w, color=val_colors, label="Validation (orange = best)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE (rad/s)")
    ax.set_title("Regularization Sweep: Train (eval) vs Validation RMSE")
    ax.set_ylim(0, max(train_vals + val_vals) * 1.24)
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.3)

    for bars in (b_tr, b_va):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, v,
                f"{v:.4f}", ha="center", va="bottom", fontsize=7.5
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_tuning_loss_plot(
    history: dict,
    best_epoch: int,
    test_mse: float,
    title: str,
    out_path: Path
):
    train_mse = np.maximum(np.asarray(history["train_mse"]), 1e-12)
    val_mse = np.maximum(np.asarray(history["val_mse"]), 1e-12)
    epochs = np.arange(1, len(train_mse) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    ax1.semilogy(epochs, train_mse, label="Train MSE", linewidth=1.8)
    ax1.semilogy(epochs, val_mse, label="Validation MSE", linewidth=1.8)
    ax1.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"Best epoch ({best_epoch})")
    ax1.axhline(test_mse, color="#187318", linestyle=":", linewidth=1.6, label=f"Test MSE ({test_mse:.4f})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE (rad²/s²) — log scale")
    ax1.set_title(f"{title} (Log Scale)")
    ax1.legend(fontsize=8)
    ax1.grid(True, which="both", alpha=0.3)

    zoom_start = len(epochs) // 5 if len(epochs) >= 10 else 0
    z_ep = epochs[zoom_start:]
    ax2.plot(z_ep, train_mse[zoom_start:], label="Train MSE", linewidth=1.8)
    ax2.plot(z_ep, val_mse[zoom_start:], label="Validation MSE", linewidth=1.8)
    if best_epoch >= z_ep[0]:
        ax2.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"Best epoch ({best_epoch})")
    ax2.axhline(test_mse, color="#187318", linestyle=":", linewidth=1.6, label=f"Test MSE ({test_mse:.4f})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE (rad²/s²)")
    ax2.set_title(f"Zoom: Epochs {z_ep[0]}–{z_ep[-1]}")
    ax2.legend(fontsize=8)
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
    residuals = preds - targets
    abs_l = np.abs(residuals[:, 0])
    abs_r = np.abs(residuals[:, 1])

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0))

    for ax, idx, label, r2_key in [
        (axes[0, 0], 0, r"Left wheel $\omega_l$", "r2_left"),
        (axes[0, 1], 1, r"Right wheel $\omega_r$", "r2_right"),
    ]:
        yt = targets[:, idx]
        yp = preds[:, idx]
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        ax.scatter(yt, yp, s=4, alpha=0.22, rasterized=True)
        ax.plot([-5, 5], [-5, 5], "r--", linewidth=1.4, label="Ideal ($y = x$)")
        ax.axvline(-5, color="gray", linestyle=":", linewidth=1.0, label=r"Actuator limits ($\pm 5$)")
        ax.axvline(5, color="gray", linestyle=":", linewidth=1.0)
        ax.axhline(-5, color="gray", linestyle=":", linewidth=1.0)
        ax.axhline(5, color="gray", linestyle=":", linewidth=1.0)
        ax.set_xlim(-5.5, 5.5)
        ax.set_ylim(-5.5, 5.5)
        ax.set_xlabel("Ground truth (rad/s)")
        ax.set_ylabel("Predicted (rad/s)")
        ax.set_title(f"{label} — $R^2$={diag[r2_key]:.4f}, RMSE={rmse:.4f} rad/s")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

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

    ax_c = axes[1, 1]
    s_l = np.sort(abs_l)
    s_r = np.sort(abs_r)
    cdf_y = np.arange(1, len(s_l) + 1) / len(s_l)
    x_cap = max(diag["p99_abs_err"] * 1.6, 0.5)

    ax_c.plot(s_l, cdf_y, label=r"$|\omega_l$ error$|$", linewidth=1.8)
    ax_c.plot(s_r, cdf_y, label=r"$|\omega_r$ error$|$", linewidth=1.8)
    ax_c.axvline(diag["p95_abs_err"], color="#187318", linestyle="--", label=f"p95 = {diag['p95_abs_err']:.3f} rad/s")
    ax_c.axvline(diag["p99_abs_err"], color=BEST_COLOR, linestyle="--", label=f"p99 = {diag['p99_abs_err']:.3f} rad/s")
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


def save_baseline_vs_tuned_plot(
    baseline_val_rmse: float,
    baseline_test_rmse: float,
    tuned_val_rmse: float,
    tuned_test_rmse: float,
    baseline_name: str,
    tuned_name: str,
    out_path: Path
):
    x = np.arange(2)
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    b1 = ax.bar(x - w / 2, [baseline_val_rmse, baseline_test_rmse], width=w, color=BASE_COLOR, label=f"train.py: {baseline_name}")
    b2 = ax.bar(x + w / 2, [tuned_val_rmse, tuned_test_rmse], width=w, color=BEST_COLOR, label=f"tune.py: {tuned_name}")
    ax.set_xticks(x)
    ax.set_xticklabels(["Validation RMSE", "Test RMSE"])
    ax.set_ylabel("RMSE (rad/s)")
    ax.set_title("Before vs After Hyperparameter Tuning")
    ax.set_ylim(0, max(baseline_val_rmse, baseline_test_rmse, tuned_val_rmse, tuned_test_rmse) * 1.25)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# ----------------------------- MAIN -------------------------------------

def main():
    seed = 42
    only_successful_train = True
    target_hidden_dims = [128, 128]
    max_epochs = 150
    plateau_patience = 20
    cosine_patience = 25
    stability_seeds = [42, 123, 7]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    TUNE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} ({device_name})")
    print(f"Dataset: {DEFAULT_NPZ_PATH}")
    print(f"Target architecture: {target_hidden_dims}")

    # Load exact same split and normalization stats as train.py
    train_loader, val_loader, test_loader, stats = create_dataloaders(
        npz_path=DEFAULT_NPZ_PATH,
        batch_size=256,
        train_ratio=0.8,
        val_ratio=0.1,
        only_successful_train=only_successful_train,
        seed=seed
    )
    X_train, y_train = loader_to_tensors(train_loader, device)
    X_val, y_val = loader_to_tensors(val_loader, device)
    X_test, y_test = loader_to_tensors(test_loader, device)
    print(f"Tensors loaded -> train: {X_train.size(0)}, val: {X_val.size(0)}, test: {X_test.size(0)}")

    t_total_start = time.perf_counter()
    results_by_key: dict[tuple, dict] = {}
    all_results: list[dict] = []
    best_overall = None  # (val_mse, result, state_dict, model, history)

    def run_or_reuse(cfg: dict) -> dict:
        nonlocal best_overall
        key = config_key(cfg)
        if key in results_by_key:
            print(f"\n[Reuse] {cfg['name']} == {results_by_key[key]['name']}")
            return results_by_key[key]

        print(f"\n=== [{cfg['stage']}] {cfg['name']} ===")
        model, state_dict, history, res = train_one_tuned_config(
            cfg, X_train, y_train, X_val, y_val, device, seed=seed
        )
        print(
            f"  -> Val MSE={res['val_mse']:.5f} | RMSE={res['val_rmse']:.4f} | "
            f"MAE={res['val_mae']:.4f} | TrainEval RMSE={res['train_eval_rmse']:.4f} | "
            f"BestEp={res['best_epoch']}/{res['epochs_trained']} | Time={res['train_time_sec']}s"
        )
        results_by_key[key] = res
        all_results.append(res)

        if best_overall is None or res["val_mse"] < best_overall[0]:
            best_overall = (res["val_mse"], res, state_dict, model, history)
        return res

    # -------- Stage 1: Grid search lr x batch_size on 128x128 ReLU --------
    lrs = [3e-4, 5e-4, 1e-3, 2e-3]
    batch_sizes = [256, 512, 1024]
    grid_rmse = np.zeros((len(lrs), len(batch_sizes)), dtype=np.float64)
    stage1_results = []

    for i, lr in enumerate(lrs):
        for j, bs in enumerate(batch_sizes):
            cfg = {
                "name": f"s1_relu_lr{format_lr(lr)}_bs{bs}",
                "stage": "stage1_lr_bs_grid",
                "hidden_dims": target_hidden_dims,
                "activation": "relu",
                "dropout": 0.0,
                "lr": lr,
                "weight_decay": 1e-4,
                "epochs": max_epochs,
                "patience": plateau_patience,
                "batch_size": bs,
                "scheduler": "plateau"
            }
            res = run_or_reuse(cfg)
            grid_rmse[i, j] = res["val_rmse"]
            stage1_results.append(res)

    best_s1 = min(stage1_results, key=lambda r: r["val_mse"])
    s1_lr = best_s1["config"]["lr"]
    s1_bs = best_s1["config"]["batch_size"]
    print(f"\n>>> Best Stage 1: {best_s1['name']} (Val RMSE={best_s1['val_rmse']:.4f})")

    # -------- Stage 2: Activation (ReLU vs GELU) x Scheduler (plateau vs cosine) --------
    stage2_results = []
    for act in ("relu", "gelu"):
        for sched in ("plateau", "cosine"):
            pat = plateau_patience if sched == "plateau" else cosine_patience
            cfg = {
                "name": f"s2_{act}_{sched}_lr{format_lr(s1_lr)}_bs{s1_bs}",
                "stage": "stage2_act_scheduler",
                "hidden_dims": target_hidden_dims,
                "activation": act,
                "dropout": 0.0,
                "lr": s1_lr,
                "weight_decay": 1e-4,
                "epochs": max_epochs,
                "patience": pat,
                "batch_size": s1_bs,
                "scheduler": sched
            }
            stage2_results.append(run_or_reuse(cfg))

    best_s2 = min(stage2_results, key=lambda r: r["val_mse"])
    s2_act = best_s2["config"]["activation"]
    s2_sched = best_s2["config"]["scheduler"]
    s2_pat = best_s2["config"]["patience"]
    print(f"\n>>> Best Stage 2: {best_s2['name']} (Val RMSE={best_s2['val_rmse']:.4f})")

    # -------- Stage 3: Isolated regularization sweep (weight_decay x dropout) --------
    reg_combos = [
        (0.0, 0.0),
        (1e-5, 0.0),
        (1e-4, 0.0),
        (1e-3, 0.0),
        (1e-4, 0.05),
        (1e-4, 0.1)
    ]
    stage3_results = []
    for wd, do in reg_combos:
        wd_str = "0" if wd == 0.0 else format_lr(wd)
        do_str = str(do).replace(".", "")
        cfg = {
            "name": f"s3_{s2_act}_{s2_sched}_wd{wd_str}_do{do_str}",
            "stage": "stage3_regularization",
            "hidden_dims": target_hidden_dims,
            "activation": s2_act,
            "dropout": do,
            "lr": s1_lr,
            "weight_decay": wd,
            "epochs": max_epochs,
            "patience": s2_pat,
            "batch_size": s1_bs,
            "scheduler": s2_sched
        }
        stage3_results.append(run_or_reuse(cfg))

    best_s3 = min(stage3_results, key=lambda r: r["val_mse"])
    print(f"\n>>> Best Stage 3: {best_s3['name']} (Val RMSE={best_s3['val_rmse']:.4f})")

    # -------- Final test evaluation on overall winner (seed=42) --------
    _, best_res, best_state, best_model, best_history = best_overall
    test_metrics = evaluate_tensors(best_model, X_test, y_test)
    test_preds, test_targets = predict_tensors(best_model, X_test, y_test)
    test_diag = compute_diagnostics(test_preds, test_targets)

    print(f"\n=== OVERALL BEST TUNED MODEL (seed={seed}): {best_res['name']} ===")
    print(
        f"Val  MSE={best_res['val_mse']:.5f} | RMSE={best_res['val_rmse']:.4f} | MAE={best_res['val_mae']:.4f}\n"
        f"Test MSE={test_metrics['mse']:.5f} | RMSE={test_metrics['rmse']:.4f} rad/s | MAE={test_metrics['mae']:.4f} rad/s\n"
        f"R2(left)={test_diag['r2_left']:.4f} | R2(right)={test_diag['r2_right']:.4f} | "
        f"p95={test_diag['p95_abs_err']:.4f} | p99={test_diag['p99_abs_err']:.4f} | max={test_diag['max_abs_err']:.4f}"
    )

    # -------- Stage 4: Multi-seed stability check on winning config --------
    print(f"\n=== [stage4_multiseed] Checking stability across seeds {stability_seeds} ===")
    seed_runs = []
    for s in stability_seeds:
        if s == seed:
            seed_runs.append({
                "seed": int(s),
                "best_epoch": best_res["best_epoch"],
                "train_time_sec": best_res["train_time_sec"],
                "val_mse": best_res["val_mse"],
                "val_rmse": best_res["val_rmse"],
                "val_mae": best_res["val_mae"],
                "test_mse": test_metrics["mse"],
                "test_rmse": test_metrics["rmse"],
                "test_mae": test_metrics["mae"]
            })
        else:
            s_model, _, _, s_res = train_one_tuned_config(
                dict(best_res["config"], stage="stage4_multiseed"),
                X_train, y_train, X_val, y_val, device, seed=s, verbose=False
            )
            s_test = evaluate_tensors(s_model, X_test, y_test)
            seed_runs.append({
                "seed": int(s),
                "best_epoch": s_res["best_epoch"],
                "train_time_sec": s_res["train_time_sec"],
                "val_mse": s_res["val_mse"],
                "val_rmse": s_res["val_rmse"],
                "val_mae": s_res["val_mae"],
                "test_mse": s_test["mse"],
                "test_rmse": s_test["rmse"],
                "test_mae": s_test["mae"]
            })
        sr = seed_runs[-1]
        print(
            f"  seed={s:3d} | Val RMSE={sr['val_rmse']:.4f} | "
            f"Test RMSE={sr['test_rmse']:.4f} | Test MAE={sr['test_mae']:.4f} | "
            f"BestEp={sr['best_epoch']} | Time={sr['train_time_sec']}s"
        )

    val_rmses_s = [r["val_rmse"] for r in seed_runs]
    test_rmses_s = [r["test_rmse"] for r in seed_runs]
    test_maes_s = [r["test_mae"] for r in seed_runs]
    stability_summary = {
        "seeds": stability_seeds,
        "runs": seed_runs,
        "val_rmse_mean": float(np.mean(val_rmses_s)),
        "val_rmse_std": float(np.std(val_rmses_s, ddof=1)),
        "test_rmse_mean": float(np.mean(test_rmses_s)),
        "test_rmse_std": float(np.std(test_rmses_s, ddof=1)),
        "test_mae_mean": float(np.mean(test_maes_s)),
        "test_mae_std": float(np.std(test_maes_s, ddof=1))
    }
    print(
        f"  -> Stability (mean ± std): Val RMSE = {stability_summary['val_rmse_mean']:.4f} ± {stability_summary['val_rmse_std']:.4f} | "
        f"Test RMSE = {stability_summary['test_rmse_mean']:.4f} ± {stability_summary['test_rmse_std']:.4f}"
    )

    total_time_sec = round(time.perf_counter() - t_total_start, 2)

    # -------- Save separate tuned checkpoint (compatible with train.load_push_policy) --------
    tuned_ckpt_path = CKPT_DIR / "best_push_policy_tuned.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "config": best_res["config"],
            "mean": np.asarray(stats["mean"], dtype=np.float32).tolist(),
            "std": np.asarray(stats["std"], dtype=np.float32).tolist(),
            "val_metrics": {
                "mse": float(best_res["val_mse"]),
                "rmse": float(best_res["val_rmse"]),
                "mae": float(best_res["val_mae"])
            },
            "test_metrics": test_metrics,
            "test_diagnostics": test_diag,
            "train_time_sec": float(best_res["train_time_sec"]),
            "best_epoch": int(best_res["best_epoch"]),
            "only_successful_train": bool(only_successful_train),
            "seed": int(seed)
        },
        tuned_ckpt_path
    )

    # -------- Compare against train.py baseline if available --------
    baseline_comparison = None
    baseline_json_path = RESULTS_DIR / "experiment_results.json"
    if baseline_json_path.exists():
        with open(baseline_json_path, "r", encoding="utf-8") as f:
            b_data = json.load(f)
        b_name = b_data["best_model"]
        b_exp = next((r for r in b_data["experiments"] if r["name"] == b_name), None)
        if b_exp is not None:
            b_val_rmse = float(b_exp["val_rmse"])
            b_test_rmse = float(b_data["best_test_metrics"]["rmse"])
            baseline_comparison = {
                "baseline_model": b_name,
                "baseline_val_rmse": b_val_rmse,
                "baseline_test_rmse": b_test_rmse,
                "tuned_model": best_res["name"],
                "tuned_val_rmse": float(best_res["val_rmse"]),
                "tuned_test_rmse": float(test_metrics["rmse"]),
                "val_rmse_delta_pct": float((best_res["val_rmse"] - b_val_rmse) / b_val_rmse * 100.0),
                "test_rmse_delta_pct": float((test_metrics["rmse"] - b_test_rmse) / b_test_rmse * 100.0)
            }
            save_baseline_vs_tuned_plot(
                b_val_rmse, b_test_rmse,
                best_res["val_rmse"], test_metrics["rmse"],
                b_name, best_res["name"],
                TUNE_RESULTS_DIR / "tune_baseline_vs_tuned.png"
            )
            print(
                f"\nComparison vs {b_name} (train.py): "
                f"Val RMSE {b_val_rmse:.4f} -> {best_res['val_rmse']:.4f} ({baseline_comparison['val_rmse_delta_pct']:+.2f}%) | "
                f"Test RMSE {b_test_rmse:.4f} -> {test_metrics['rmse']:.4f} ({baseline_comparison['test_rmse_delta_pct']:+.2f}%)"
            )

    # -------- Save tuning JSON summary --------
    summary = {
        "device": str(device),
        "device_name": device_name,
        "only_successful_train": bool(only_successful_train),
        "seed": int(seed),
        "target_hidden_dims": target_hidden_dims,
        "total_tuning_time_sec": total_time_sec,
        "best_stage1_model": best_s1["name"],
        "best_stage2_model": best_s2["name"],
        "best_stage3_model": best_s3["name"],
        "best_model": best_res["name"],
        "best_test_metrics": test_metrics,
        "best_test_diagnostics": test_diag,
        "grid_search": {
            "lrs": lrs,
            "batch_sizes": batch_sizes,
            "val_rmse_matrix": grid_rmse.tolist()
        },
        "multiseed_stability": stability_summary,
        "baseline_comparison": baseline_comparison,
        "experiments": all_results
    }
    summary_path = TUNE_RESULTS_DIR / "tuning_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # -------- Save plots --------
    save_grid_heatmap(
        lrs, batch_sizes, grid_rmse,
        "Stage 1 Grid Search (128x128 ReLU) — Val RMSE",
        TUNE_RESULTS_DIR / "tune_grid_lr_bs.png"
    )
    save_scheduler_activation_plot(
        stage2_results, best_s2["name"],
        TUNE_RESULTS_DIR / "tune_scheduler_activation.png"
    )
    save_regularization_plot(
        stage3_results, best_s3["name"],
        TUNE_RESULTS_DIR / "tune_regularization.png"
    )
    save_tuning_loss_plot(
        best_history, best_res["best_epoch"], test_metrics["mse"],
        f"Loss Curves — {best_res['name']}",
        TUNE_RESULTS_DIR / "tune_best_training_curves.png"
    )
    save_test_diagnostics_plot(
        test_preds, test_targets, test_diag, best_res["name"],
        TUNE_RESULTS_DIR / "tune_test_diagnostics.png"
    )

    print(
        f"\nTotal tuning time: {total_time_sec:.1f}s\n"
        f"Saved:\n- {tuned_ckpt_path}\n- {summary_path}\n- All plots in {TUNE_RESULTS_DIR}"
    )


if __name__ == "__main__":
    main()