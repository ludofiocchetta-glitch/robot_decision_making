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

from maze_dataset import DEFAULT_NPZ_PATH, create_dataloaders

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "checkpoints"
RESULTS_DIR = BASE_DIR / "results"

# Actuator order matching build_ant_xml (eff0..eff7)
JOINT_NAMES = [
    "hip_fl", "ankle_fl",
    "hip_fr", "ankle_fr",
    "hip_bl", "ankle_bl",
    "hip_br", "ankle_br"
]
HIP_INDICES = [0, 2, 4, 6]
ANKLE_INDICES = [1, 3, 5, 7]
ACTUATOR_LIMIT = 1.0

BEST_COLOR = "#4900bf"
BASE_COLOR = "#65b1e8"
EXTRA_COLORS = [
    "#1a547d", "#187318",  "#9467bd", "#8c564b",
    "#17cfad", "#860a61", "#94782a", "#525252",
]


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
    if name == "silu":
        return nn.SiLU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Unsupported activation: {name}")


def is_linear_baseline(config: dict) -> bool:
    return config.get("arch", "mlp").lower() == "mlp" and len(config.get("hidden_dims", [])) == 0


class AntWalkMLP(nn.Module):
    """Regression MLP: ego-centric state (28) -> joint torques (8)."""

    def __init__(
        self,
        input_dim: int = 28,
        output_dim: int = 8,
        hidden_dims: tuple[int, ...] = (256, 256),
        activation: str = "silu",
        dropout: float = 0.0,
        use_layernorm: bool = False,
        output_activation: str = "linear"
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            if use_layernorm:
                layers.append(nn.LayerNorm(h_dim))
            layers.append(get_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, output_dim))
        out_act = output_activation.lower()
        if out_act == "tanh":
            layers.append(nn.Tanh())
        elif out_act != "linear":
            raise ValueError(f"Unsupported output_activation: {output_activation}")

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    """Pre-norm residual block for continuous locomotion regression."""

    def __init__(
        self,
        dim: int,
        activation: str = "silu",
        dropout: float = 0.0,
        use_layernorm: bool = True
    ):
        super().__init__()
        layers: list[nn.Module] = []
        if use_layernorm:
            layers.append(nn.LayerNorm(dim))
        layers.append(nn.Linear(dim, dim))
        layers.append(get_activation(activation))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dim, dim))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class AntWalkResMLP(nn.Module):
    """Residual MLP: input projection -> N residual blocks -> torque head."""

    def __init__(
        self,
        input_dim: int = 28,
        output_dim: int = 8,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        activation: str = "silu",
        dropout: float = 0.0,
        use_layernorm: bool = True,
        output_activation: str = "linear"
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            get_activation(activation)
        )
        self.blocks = nn.Sequential(
            *[
                ResidualBlock(
                    dim=hidden_dim,
                    activation=activation,
                    dropout=dropout,
                    use_layernorm=use_layernorm,
                )
                for _ in range(num_blocks)
            ]
        )
        head_layers: list[nn.Module] = []
        if use_layernorm:
            head_layers.append(nn.LayerNorm(hidden_dim))
        head_layers.append(nn.Linear(hidden_dim, output_dim))
        out_act = output_activation.lower()
        if out_act == "tanh":
            head_layers.append(nn.Tanh())
        elif out_act != "linear":
            raise ValueError(f"Unsupported output_activation: {output_activation}")
        self.head = nn.Sequential(*head_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.blocks(h)
        return self.head(h)


def build_model(config: dict, input_dim: int = 28, output_dim: int = 8) -> nn.Module:
    arch = config.get("arch", "mlp").lower()
    if arch == "mlp":
        return AntWalkMLP(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dims=tuple(config.get("hidden_dims", [])),
            activation=config.get("activation", "silu"),
            dropout=float(config.get("dropout", 0.0)),
            use_layernorm=bool(config.get("use_layernorm", False)),
            output_activation=config.get("output_activation", "linear")
        )
    if arch == "resmlp":
        return AntWalkResMLP(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=int(config["hidden_dim"]),
            num_blocks=int(config["num_blocks"]),
            activation=config.get("activation", "silu"),
            dropout=float(config.get("dropout", 0.0)),
            use_layernorm=bool(config.get("use_layernorm", True)),
            output_activation=config.get("output_activation", "linear")
        )
    raise ValueError(f"Unsupported architecture: {arch}")


def make_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    opt_name = config.get("optimizer", "adam").lower()
    lr = float(config["lr"])
    wd = float(config.get("weight_decay", 0.0))
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def infer_io_dims(loader) -> tuple[int, int]:
    xb, yb = next(iter(loader))
    if xb.ndim != 2 or yb.ndim != 2:
        raise ValueError(
            f"Expected 2D input and target batches, got x={tuple(xb.shape)}, y={tuple(yb.shape)}"
        )
    return int(xb.size(1)), int(yb.size(1))


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    sq_err_sum = 0.0
    abs_err_sum = 0.0
    total_elems = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        diff = model(xb) - yb
        sq_err_sum += torch.sum(diff * diff).item()
        abs_err_sum += torch.sum(torch.abs(diff)).item()
        total_elems += yb.numel()

    mse = sq_err_sum / total_elems
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(abs_err_sum / total_elems)
    }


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


def compute_diagnostics(
    preds: np.ndarray,
    targets: np.ndarray,
    joint_names: list[str] | None = None,
) -> dict:
    if joint_names is None:
        n_out = targets.shape[1]
        joint_names = JOINT_NAMES if n_out == len(JOINT_NAMES) else [f"j{i}" for i in range(n_out)]
    if len(joint_names) != targets.shape[1]:
        raise ValueError(
            f"Mismatch between joint_names ({len(joint_names)}) and output dim ({targets.shape[1]})"
        )

    residuals = preds - targets
    abs_err = np.abs(residuals).ravel()
    preds_clipped = np.clip(preds, -ACTUATOR_LIMIT, ACTUATOR_LIMIT)
    clipped_diff = preds_clipped - targets

    per_joint = {}
    for j, name in enumerate(joint_names):
        r = residuals[:, j]
        per_joint[name] = {
            "r2": r2_score_np(targets[:, j], preds[:, j]),
            "rmse": float(np.sqrt(np.mean(r * r))),
            "mae": float(np.mean(np.abs(r)))
        }

    r2_vals = [per_joint[n]["r2"] for n in joint_names]
    hip_r2 = (
        float(np.mean([per_joint[joint_names[i]]["r2"] for i in HIP_INDICES]))
        if targets.shape[1] == 8
        else float(np.mean(r2_vals))
    )
    ankle_r2 = (
        float(np.mean([per_joint[joint_names[i]]["r2"] for i in ANKLE_INDICES]))
        if targets.shape[1] == 8
        else float(np.mean(r2_vals))
    )

    return {
        "r2_mean": float(np.mean(r2_vals)),
        "r2_hips_mean": hip_r2,
        "r2_ankles_mean": ankle_r2,
        "per_joint": per_joint,
        "mean_residual": float(np.mean(residuals)),
        "std_residual": float(np.std(residuals)),
        "p95_abs_err": float(np.percentile(abs_err, 95)),
        "p99_abs_err": float(np.percentile(abs_err, 99)),
        "max_abs_err": float(np.max(abs_err)),
        "clipped_rmse": float(np.sqrt(np.mean(clipped_diff * clipped_diff))),
        "clipped_mae": float(np.mean(np.abs(clipped_diff))),
        "frac_pred_out_of_range": float(np.mean(np.abs(preds) > ACTUATOR_LIMIT))
    }


def train_one_config(
    config: dict,
    train_loader,
    val_loader,
    input_dim: int,
    output_dim: int,
    device: torch.device,
    seed: int = 42
):
    set_seed(seed)

    model = build_model(config, input_dim=input_dim, output_dim=output_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = make_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    grad_clip = config.get("grad_clip", None)

    best_val = {"mse": float("inf"), "rmse": float("inf"), "mae": float("inf")}
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0
    history = {"train_mse": [], "val_mse": [], "val_mae": [], "lr": []}

    t0 = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_sq_sum = 0.0
        n_train_elems = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()

            train_sq_sum += loss.item() * yb.numel()
            n_train_elems += yb.numel()

        train_mse = train_sq_sum / n_train_elems
        val_metrics = evaluate(model, val_loader, device)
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
                f"train_mse={train_mse:.5f} | val_mse={val_metrics['mse']:.5f} | "
                f"val_mae={val_metrics['mae']:.4f} | lr={lr_now:.1e}"
            )

        if epochs_no_improve >= config["patience"]:
            print(f"Early stopping at epoch {epoch} (best={best_epoch})")
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    train_eval_metrics = evaluate(model, train_loader, device)

    result = {
        "name": config["name"],
        "config": config,
        "params": int(count_parameters(model)),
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
    ax.set_ylabel("Validation RMSE (norm. torque)")
    ax.tick_params(axis="x", rotation=28)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
        tick.set_fontsize(8)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, max(vals) * 1.24)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5
        )


def save_comparison_plot(results: list[dict], best_name: str, out_path: Path):
    """Two-panel bar chart: all configurations (left) and neural-only zoom (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))
    _draw_bars(ax1, results, best_name, "All Configurations (Validation RMSE)")
    neural_only = [r for r in results if not is_linear_baseline(r["config"])]
    _draw_bars(ax2, neural_only, best_name, "Zoom: Neural Models Only (purple = best)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_loss_plot(
    history: dict,
    best_epoch: int,
    test_mse: float,
    title: str,
    out_path: Path
):
    """Two-panel loss plot: full log-scale curve + linear zoom on late epochs."""
    train_mse = np.maximum(np.asarray(history["train_mse"]), 1e-12)
    val_mse = np.maximum(np.asarray(history["val_mse"]), 1e-12)
    epochs = np.arange(1, len(train_mse) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    ax1.semilogy(epochs, train_mse, label="Train MSE", linewidth=1.8)
    ax1.semilogy(epochs, val_mse, label="Validation MSE", linewidth=1.8)
    ax1.axvline(
        best_epoch, color="gray", linestyle="--", linewidth=1.2,
        label=f"Best epoch ({best_epoch})"
    )
    ax1.axhline(
        test_mse, color="#187318", linestyle=":", linewidth=1.6,
        label=f"Test MSE ({test_mse:.5f})"
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE (norm. torque²) — log scale")
    ax1.set_title(f"{title} (Log Scale)")
    ax1.legend(fontsize=8)
    ax1.grid(True, which="both", alpha=0.3)

    zoom_start = len(epochs) // 5 if len(epochs) >= 10 else 0
    z_ep = epochs[zoom_start:]
    ax2.plot(z_ep, train_mse[zoom_start:], label="Train MSE", linewidth=1.8)
    ax2.plot(z_ep, val_mse[zoom_start:], label="Validation MSE", linewidth=1.8)
    if best_epoch >= z_ep[0]:
        ax2.axvline(
            best_epoch, color="gray", linestyle="--", linewidth=1.2,
            label=f"Best epoch ({best_epoch})"
        )
    ax2.axhline(
        test_mse, color="#187318", linestyle=":", linewidth=1.6,
        label=f"Test MSE ({test_mse:.5f})"
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE (norm. torque²)")
    ax2.set_title(f"Zoom: Epochs {z_ep[0]}–{z_ep[-1]}")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_all_val_curves_plot(results: list[dict], best_name: str, out_path: Path):
    """Log-scale Validation MSE curves comparing all configurations together."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    color_idx = 0

    for r in results:
        name = r["name"]
        val_mse = np.maximum(np.asarray(r["history"]["val_mse"]), 1e-12)
        ep = np.arange(1, len(val_mse) + 1)

        if is_linear_baseline(r["config"]):
            ax.semilogy(
                ep, val_mse, label=name, linestyle="--",
                color="gray", alpha=0.85, linewidth=1.6
            )
        elif name == best_name:
            ax.semilogy(
                ep, val_mse, label=f"{name} (best)",
                color=BEST_COLOR, linewidth=2.6, zorder=5
            )
        else:
            color = EXTRA_COLORS[color_idx % len(EXTRA_COLORS)]
            color_idx += 1
            ls = "-." if r["config"].get("arch", "mlp") == "resmlp" else "-"
            ax.semilogy(
                ep, val_mse, label=name, color=color, linestyle=ls, linewidth=1.6, alpha=0.9
            )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE (norm. torque²) — log scale")
    ax.set_title("Validation MSE Across All Configurations")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_efficiency_tradeoff_plot(results: list[dict], best_name: str, out_path: Path):
    """Neural models only: Validation RMSE vs parameter count (log X) and vs training time."""
    neural = [r for r in results if not is_linear_baseline(r["config"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    for r in neural:
        is_best = r["name"] == best_name
        is_res = r["config"].get("arch", "mlp") == "resmlp"
        color = BEST_COLOR if is_best else BASE_COLOR
        marker = "*" if is_best else ("s" if is_res else "o")
        size = 200 if is_best else 75

        ax1.scatter(r["params"], r["val_rmse"], color=color, marker=marker, s=size, zorder=4)
        ax1.annotate(
            r["name"],
            (r["params"], r["val_rmse"]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5
        )

        ax2.scatter(r["train_time_sec"], r["val_rmse"], color=color, marker=marker, s=size, zorder=4)
        ax2.annotate(
            r["name"],
            (r["train_time_sec"], r["val_rmse"]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5
        )

    params_vals = [r["params"] for r in neural]
    ax1.set_xscale("log")
    ax1.set_xlim(min(params_vals) * 0.7, max(params_vals) * 3.5)
    ax1.margins(y=0.18)
    ax1.set_xlabel("Trainable Parameters (log scale)")
    ax1.set_ylabel("Validation RMSE (norm. torque)")
    ax1.set_title("Validation RMSE vs Capacity (o=MLP, s=ResMLP, *=best)")
    ax1.grid(True, which="both", alpha=0.3)

    times = [r["train_time_sec"] for r in neural]
    t_span = max(max(times) - min(times), 1.0)
    ax2.set_xlim(min(times) - t_span * 0.15, max(times) + t_span * 0.75)
    ax2.margins(y=0.18)
    ax2.set_xlabel("Training Time (s)")
    ax2.set_ylabel("Validation RMSE (norm. torque)")
    ax2.set_title("Validation RMSE vs Training Time")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_test_diagnostics_plot(
    preds: np.ndarray,
    targets: np.ndarray,
    diag: dict,
    model_name: str,
    out_path: Path,
    joint_names: list[str] | None = None
):
    """2x2 summary diagnostics: overall scatter, per-joint RMSE/R2, residuals, abs error CDF."""
    if joint_names is None:
        joint_names = list(diag["per_joint"].keys())

    residuals = preds - targets
    rng = np.random.default_rng(0)
    flat_t = targets.ravel()
    flat_p = preds.ravel()
    max_pts = 40000
    if flat_t.size > max_pts:
        idx = rng.choice(flat_t.size, size=max_pts, replace=False)
        flat_t_s, flat_p_s = flat_t[idx], flat_p[idx]
    else:
        flat_t_s, flat_p_s = flat_t, flat_p

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.0))

    # Top-left: All joints Pred vs Ground Truth
    ax_s = axes[0, 0]
    ax_s.scatter(flat_t_s, flat_p_s, s=3, alpha=0.16, rasterized=True)
    ax_s.plot([-1, 1], [-1, 1], "r--", linewidth=1.4, label="Ideal ($y = x$)")
    for lim in (-ACTUATOR_LIMIT, ACTUATOR_LIMIT):
        ax_s.axvline(lim, color="gray", linestyle=":", linewidth=1.0)
        ax_s.axhline(lim, color="gray", linestyle=":", linewidth=1.0)
    ax_s.set_xlim(-1.25, 1.25)
    ax_s.set_ylim(-1.25, 1.25)
    ax_s.set_xlabel("Ground truth torque")
    ax_s.set_ylabel("Predicted torque")
    ax_s.set_title(
        f"All Joints — mean $R^2$={diag['r2_mean']:.4f} | "
        f"clipped RMSE={diag['clipped_rmse']:.4f} "
        f"(out-of-range: {diag['frac_pred_out_of_range'] * 100:.2f}%)"
    )
    ax_s.legend(fontsize=8, loc="upper left")
    ax_s.grid(True, alpha=0.3)

    # Top-right: Per-joint RMSE bars with R2 labels
    ax_j = axes[0, 1]
    rmses = [diag["per_joint"][n]["rmse"] for n in joint_names]
    r2s = [diag["per_joint"][n]["r2"] for n in joint_names]
    bar_colors = [BASE_COLOR if "hip" in n else BEST_COLOR for n in joint_names]
    bars = ax_j.bar(joint_names, rmses, color=bar_colors)
    ax_j.set_ylim(0, max(rmses) * 1.28)
    ax_j.set_ylabel("Test RMSE (norm. torque)")
    ax_j.set_title(
        f"Per-Joint RMSE (blue=hip R²={diag['r2_hips_mean']:.3f}, "
        f"purple=ankle R²={diag['r2_ankles_mean']:.3f})"
    )
    ax_j.tick_params(axis="x", rotation=25)
    for tick in ax_j.get_xticklabels():
        tick.set_ha("right")
    ax_j.grid(True, axis="y", alpha=0.3)
    for bar, v, r2 in zip(bars, rmses, r2s):
        ax_j.text(
            bar.get_x() + bar.get_width() / 2,
            v,
            f"{v:.3f}\n($R^2$={r2:.2f})",
            ha="center",
            va="bottom",
            fontsize=7
        )

    # Bottom-left: Residuals histogram (hips vs ankles, log Y)
    ax_h = axes[1, 0]
    bins = np.linspace(float(np.min(residuals)), float(np.max(residuals)), 81)
    if targets.shape[1] == 8:
        res_hips = residuals[:, HIP_INDICES].ravel()
        res_ankles = residuals[:, ANKLE_INDICES].ravel()
        ax_h.hist(res_hips, bins=bins, alpha=0.55, color=BASE_COLOR, label="Hip residuals")
        ax_h.hist(res_ankles, bins=bins, alpha=0.55, color=BEST_COLOR, label="Ankle residuals")
    else:
        ax_h.hist(residuals.ravel(), bins=bins, alpha=0.65, color=BASE_COLOR, label="Residuals")
    ax_h.set_yscale("log")
    ax_h.set_xlabel("Prediction error: pred - target (norm. torque)")
    ax_h.set_ylabel("Count (log scale)")
    ax_h.set_title(
        f"Residual Distribution (mean={diag['mean_residual']:.4f}, std={diag['std_residual']:.4f})"
    )
    ax_h.legend(fontsize=8)
    ax_h.grid(True, which="both", alpha=0.3)

    # Bottom-right: Empirical CDF of absolute error
    ax_c = axes[1, 1]
    all_abs = np.sort(np.abs(residuals).ravel())
    cdf_all = np.arange(1, all_abs.size + 1) / all_abs.size
    ax_c.plot(all_abs, cdf_all, color="#1a547d", linewidth=1.8, label="All joints")
    if targets.shape[1] == 8:
        h_abs = np.sort(np.abs(residuals[:, HIP_INDICES]).ravel())
        a_abs = np.sort(np.abs(residuals[:, ANKLE_INDICES]).ravel())
        ax_c.plot(
            h_abs, np.arange(1, h_abs.size + 1) / h_abs.size,
            color=BASE_COLOR, linestyle="--", linewidth=1.5, label="Hips"
        )
        ax_c.plot(
            a_abs, np.arange(1, a_abs.size + 1) / a_abs.size,
            color=BEST_COLOR, linestyle="--", linewidth=1.5, label="Ankles"
        )
    ax_c.axvline(
        diag["p95_abs_err"], color="#187318", linestyle="--",
        label=f"p95 = {diag['p95_abs_err']:.3f}"
    )
    ax_c.axvline(
        diag["p99_abs_err"], color="#9467bd", linestyle="--",
        label=f"p99 = {diag['p99_abs_err']:.3f}"
    )
    ax_c.set_xlim(0, max(diag["p99_abs_err"] * 1.5, 0.2))
    ax_c.set_ylim(0, 1.02)
    ax_c.set_xlabel("Absolute error (norm. torque)")
    ax_c.set_ylabel("Fraction of test elements")
    ax_c.set_title(f"Absolute Error CDF (max error = {diag['max_abs_err']:.3f})")
    ax_c.legend(fontsize=8, loc="lower right")
    ax_c.grid(True, alpha=0.3)

    fig.suptitle(f"Test Set Diagnostics — {model_name}", fontsize=13, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_per_joint_scatter_plot(
    preds: np.ndarray,
    targets: np.ndarray,
    diag: dict,
    model_name: str,
    out_path: Path,
    joint_names: list[str] | None = None
):
    """2x4 Predicted vs Ground Truth grid (row 0 = hips, row 1 = ankles)."""
    if targets.shape[1] != 8:
        return
    if joint_names is None:
        joint_names = list(diag["per_joint"].keys())

    rng = np.random.default_rng(0)
    n = targets.shape[0]
    max_pts = 20000
    idx = rng.choice(n, size=max_pts, replace=False) if n > max_pts else np.arange(n)

    ordered_rows = [HIP_INDICES, ANKLE_INDICES]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), sharex=True, sharey=True)

    for r_i, col_indices in enumerate(ordered_rows):
        for c_i, j_idx in enumerate(col_indices):
            ax = axes[r_i, c_i]
            j_name = joint_names[j_idx]
            metrics = diag["per_joint"][j_name]
            ax.scatter(targets[idx, j_idx], preds[idx, j_idx], s=2.5, alpha=0.18, rasterized=True)
            ax.plot([-1, 1], [-1, 1], "r--", linewidth=1.2)
            for lim in (-ACTUATOR_LIMIT, ACTUATOR_LIMIT):
                ax.axvline(lim, color="gray", linestyle=":", linewidth=0.9)
                ax.axhline(lim, color="gray", linestyle=":", linewidth=0.9)
            ax.set_xlim(-1.25, 1.25)
            ax.set_ylim(-1.25, 1.25)
            ax.set_title(
                f"{j_name}\n$R^2$={metrics['r2']:.4f} | RMSE={metrics['rmse']:.4f}",
                fontsize=9
            )
            ax.grid(True, alpha=0.3)
            if r_i == 1:
                ax.set_xlabel("Ground truth")
            if c_i == 0:
                ax.set_ylabel("Predicted")

    fig.suptitle(f"Per-Joint Torque Predictions — {model_name}", fontsize=13, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def load_walk_policy(checkpoint_path: str | Path, device: str = "cpu"):
    """Load trained AntWalk policy model and standardization stats for AntWalkController."""
    dev = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=True)
    cfg = ckpt["config"]

    model = build_model(
        cfg,
        input_dim=int(ckpt.get("input_dim", 28)),
        output_dim=int(ckpt.get("output_dim", 8))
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
        seed=seed
    )

    input_dim, output_dim = infer_io_dims(train_loader)
    mean_arr = np.asarray(stats["mean"], dtype=np.float32)
    std_arr = np.asarray(stats["std"], dtype=np.float32)
    if mean_arr.shape[0] != input_dim or std_arr.shape[0] != input_dim:
        raise ValueError(
            f"Normalization stats length ({mean_arr.shape[0]}, {std_arr.shape[0]}) "
            f"does not match input_dim ({input_dim})"
        )

    joint_names = list(stats.get("action_names", JOINT_NAMES))
    if len(joint_names) != output_dim:
        joint_names = [f"j{i}" for i in range(output_dim)]
    feature_names = list(stats.get("feature_names", [f"f{i}" for i in range(input_dim)]))

    print(f"Shapes -> input_dim={input_dim}, output_dim={output_dim}")

    configs = [
        # Linear baseline to justify non-linear modeling of periodic legged gait
        {
            "name": "linear_baseline",
            "arch": "mlp",
            "hidden_dims": [],
            "activation": "relu",
            "dropout": 0.0,
            "use_layernorm": False,
            "output_activation": "linear",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "grad_clip": None,
            "epochs": 40,
            "patience": 8,
            "batch_size": batch_size
        },
        {
            "name": "mlp_128x128_relu",
            "arch": "mlp",
            "hidden_dims": [128, 128],
            "activation": "relu",
            "dropout": 0.0,
            "use_layernorm": False,
            "output_activation": "linear",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": None,
            "epochs": 60,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_256x256_relu",
            "arch": "mlp",
            "hidden_dims": [256, 256],
            "activation": "relu",
            "dropout": 0.0,
            "use_layernorm": False,
            "output_activation": "linear",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": None,
            "epochs": 60,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_256x256_tanh",
            "arch": "mlp",
            "hidden_dims": [256, 256],
            "activation": "tanh",
            "dropout": 0.0,
            "use_layernorm": False,
            "output_activation": "linear",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": None,
            "epochs": 60,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_256x256_gelu",
            "arch": "mlp",
            "hidden_dims": [256, 256],
            "activation": "gelu",
            "dropout": 0.0,
            "use_layernorm": False,
            "output_activation": "linear",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": None,
            "epochs": 60,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_256x256_silu",
            "arch": "mlp",
            "hidden_dims": [256, 256],
            "activation": "silu",
            "dropout": 0.0,
            "use_layernorm": False,
            "output_activation": "linear",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": None,
            "epochs": 60,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_256x256_silu_tanh_out",
            "arch": "mlp",
            "hidden_dims": [256, 256],
            "activation": "silu",
            "dropout": 0.0,
            "use_layernorm": False,
            "output_activation": "tanh",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": None,
            "epochs": 60,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "mlp_512x256x128_silu_do01",
            "arch": "mlp",
            "hidden_dims": [512, 256, 128],
            "activation": "silu",
            "dropout": 0.1,
            "use_layernorm": False,
            "output_activation": "linear",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": 1.0,
            "epochs": 60,
            "patience": 10,
            "batch_size": batch_size
        },
        {
            "name": "resmlp_256x2_silu_ln",
            "arch": "resmlp",
            "hidden_dims": [],
            "hidden_dim": 256,
            "num_blocks": 2,
            "activation": "silu",
            "dropout": 0.0,
            "use_layernorm": True,
            "output_activation": "linear",
            "optimizer": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": 1.0,
            "epochs": 60,
            "patience": 10,
            "batch_size": batch_size
        }
    ]

    all_results = []
    best_overall = None  # (val_mse, result, state_dict, model, history)

    for cfg in configs:
        print(f"\n=== Training: {cfg['name']} ===")
        model, state_dict, history, res = train_one_config(
            cfg, train_loader, val_loader, input_dim, output_dim, device, seed=seed
        )
        print(
            f"  -> Val MSE={res['val_mse']:.5f} | RMSE={res['val_rmse']:.4f} | "
            f"MAE={res['val_mae']:.4f} | TrainEval RMSE={res['train_eval_rmse']:.4f} | "
            f"Time={res['train_time_sec']}s | Params={res['params']}"
        )
        all_results.append(res)

        if best_overall is None or res["val_mse"] < best_overall[0]:
            best_overall = (res["val_mse"], res, state_dict, model, history)

    _, best_res, best_state, best_model, best_history = best_overall

    # Final evaluation on the test set performed only on the winning model
    test_metrics = evaluate(best_model, test_loader, device)
    test_preds, test_targets = predict_loader(best_model, test_loader, device)
    test_diag = compute_diagnostics(test_preds, test_targets, joint_names=joint_names)

    print(f"\n=== BEST MODEL: {best_res['name']} ===")
    print(
        f"Test MSE={test_metrics['mse']:.5f} | "
        f"RMSE={test_metrics['rmse']:.4f} | MAE={test_metrics['mae']:.4f} | "
        f"Clipped RMSE={test_diag['clipped_rmse']:.4f}"
    )
    print(
        f"R2 mean={test_diag['r2_mean']:.4f} (hips={test_diag['r2_hips_mean']:.4f}, "
        f"ankles={test_diag['r2_ankles_mean']:.4f}) | "
        f"p95={test_diag['p95_abs_err']:.4f} | p99={test_diag['p99_abs_err']:.4f} | "
        f"max={test_diag['max_abs_err']:.4f}"
    )

    ckpt_path = CKPT_DIR / "best_walk_policy.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "config": best_res["config"],
            "input_dim": int(input_dim),
            "output_dim": int(output_dim),
            "feature_names": feature_names,
            "action_names": joint_names,
            "mean": mean_arr.tolist(),
            "std": std_arr.tolist(),
            "val_metrics": {
                "mse": float(best_res["val_mse"]),
                "rmse": float(best_res["val_rmse"]),
                "mae": float(best_res["val_mae"])
            },
            "test_metrics": test_metrics,
            "test_diagnostics": test_diag,
            "train_time_sec": float(best_res["train_time_sec"]),
            "best_epoch": int(best_res["best_epoch"]),
            "seed": int(seed)
        },
        ckpt_path
    )

    summary = {
        "device": str(device),
        "seed": int(seed),
        "input_dim": int(input_dim),
        "output_dim": int(output_dim),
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
        test_preds, test_targets, test_diag, best_res["name"],
        RESULTS_DIR / "test_diagnostics.png", joint_names=joint_names
    )
    save_per_joint_scatter_plot(
        test_preds, test_targets, test_diag, best_res["name"],
        RESULTS_DIR / "test_per_joint_scatter.png", joint_names=joint_names
    )

    print(f"\nSaved:\n- {ckpt_path}\n- {summary_path}\n- plots in {RESULTS_DIR}")


if __name__ == "__main__":
    main()