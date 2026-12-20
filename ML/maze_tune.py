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

from maze_dataset import DEFAULT_NPZ_PATH, create_dataloaders
from maze_train import (
    CKPT_DIR,
    JOINT_NAMES,
    RESULTS_DIR,
    build_model,
    compute_diagnostics,
    count_parameters,
    is_linear_baseline,
    make_optimizer,
    save_per_joint_scatter_plot,
    save_test_diagnostics_plot,
    set_seed
)

TUNE_RESULTS_DIR = RESULTS_DIR / "tuning"
BEST_COLOR = "#4900bf"
BASE_COLOR = "#65b1e8"
ACT_COLORS = {
    "relu": "#1a547d",
    "gelu": "#187318",
    "silu": "#9467bd",
    "tanh":  "#8c564b"
}
SCHED_LINESTYLES = {
    "plateau": "--",
    "cosine": "-"
}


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
        "mae": float(abs_err_sum / total_elems)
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


def resolve_target_arch(baseline_json_path: Path) -> tuple[dict, str]:
    """Read winning neural architecture and activation from maze_train.py results."""
    if baseline_json_path.exists():
        with open(baseline_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        best_name = data.get("best_model")
        for exp in data.get("experiments", []):
            if exp["name"] == best_name and not is_linear_baseline(exp["config"]):
                cfg = dict(exp["config"])
                return {
                    "arch": cfg.get("arch", "mlp"),
                    "hidden_dims": list(cfg.get("hidden_dims", [])),
                    "hidden_dim": cfg.get("hidden_dim", 256),
                    "num_blocks": cfg.get("num_blocks", 2),
                    "use_layernorm": bool(cfg.get("use_layernorm", False)),
                    "activation": cfg.get("activation", "relu").lower(),
                    "output_activation": cfg.get("output_activation", "linear"),
                    "optimizer": cfg.get("optimizer", "adam").lower(),
                    "grad_clip": cfg.get("grad_clip", None),
                }, best_name

    fallback = {
        "arch": "mlp",
        "hidden_dims": [256, 256],
        "hidden_dim": 0,
        "num_blocks": 0,
        "use_layernorm": False,
        "activation": "relu",
        "output_activation": "linear",
        "optimizer": "adam",
        "grad_clip": None
    }
    return fallback, "fallback_mlp_256x256_relu"


def arch_label(arch_spec: dict) -> str:
    act = arch_spec.get("activation", "relu").upper()
    if arch_spec["arch"] == "resmlp":
        ln = "_ln" if arch_spec["use_layernorm"] else ""
        return f"ResMLP {arch_spec['hidden_dim']}x{arch_spec['num_blocks']}{ln} ({act})"
    dims = "x".join(str(d) for d in arch_spec["hidden_dims"])
    ln = "_ln" if arch_spec["use_layernorm"] else ""
    return f"MLP {dims}{ln} ({act})"


def config_key(cfg: dict) -> tuple:
    grad_clip = cfg.get("grad_clip", None)
    return (
        cfg.get("arch", "mlp").lower(),
        tuple(cfg.get("hidden_dims", [])),
        int(cfg.get("hidden_dim", 0)),
        int(cfg.get("num_blocks", 0)),
        bool(cfg.get("use_layernorm", False)),
        cfg.get("output_activation", "linear").lower(),
        cfg["activation"].lower(),
        cfg.get("optimizer", "adam").lower(),
        float(cfg["lr"]),
        int(cfg["batch_size"]),
        cfg["scheduler"].lower(),
        float(cfg["weight_decay"]),
        float(cfg["dropout"]),
        None if grad_clip is None else float(grad_clip),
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

    input_dim = int(X_train.size(1))
    output_dim = int(y_train.size(1))
    model = build_model(config, input_dim=input_dim, output_dim=output_dim).to(device)

    criterion = nn.MSELoss()
    lr = float(config["lr"])
    epochs = int(config["epochs"])
    bs = int(config["batch_size"])
    scheduler_name = config["scheduler"].lower()
    grad_clip = config.get("grad_clip", None)

    optimizer = make_optimizer(model, config)

    if scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=6
        )
    elif scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=lr * 1e-2
        )
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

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
        train_sq_sum = 0.0

        for start in range(0, n_train, bs):
            idx = perm[start : start + bs]
            xb = X_train[idx]
            yb = y_train[idx]

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()

            train_sq_sum += loss.item() * yb.numel()

        train_mse = train_sq_sum / total_train_elems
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

    clean_cfg = {
        "name": config["name"],
        "arch": config.get("arch", "mlp").lower(),
        "hidden_dims": [int(h) for h in config.get("hidden_dims", [])],
        "hidden_dim": int(config.get("hidden_dim", 0)),
        "num_blocks": int(config.get("num_blocks", 0)),
        "use_layernorm": bool(config.get("use_layernorm", False)),
        "output_activation": config.get("output_activation", "linear").lower(),
        "activation": config["activation"].lower(),
        "optimizer": config.get("optimizer", "adam").lower(),
        "dropout": float(config["dropout"]),
        "lr": float(config["lr"]),
        "weight_decay": float(config["weight_decay"]),
        "grad_clip": None if grad_clip is None else float(grad_clip),
        "epochs": int(epochs),
        "patience": int(config["patience"]),
        "batch_size": int(bs),
        "scheduler": scheduler_name
    }

    result = {
        "name": config["name"],
        "stage": config["stage"],
        "seed": int(seed),
        "config": clean_cfg,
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
    cbar.set_label("Validation RMSE (norm. torque)")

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
                color=txt_color, fontweight=weight, fontsize=10
            )

    rect = patches.Rectangle(
        (best_j - 0.5, best_i - 0.5), 1, 1,
        linewidth=2.8, edgecolor=BEST_COLOR, facecolor="none"
    )
    ax.add_patch(rect)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_optimizer_scheduler_plot(
    stage2_results: list[dict],
    best_name: str,
    out_path: Path
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1))

    opt_colors = {
        "adam": ACT_COLORS["relu"],
        "adamw": ACT_COLORS["gelu"]
    }

    labels = [
        f"{r['config']['optimizer'].upper()}\n{r['config']['scheduler']}"
        for r in stage2_results
    ]
    vals = [r["val_rmse"] for r in stage2_results]
    colors = [BEST_COLOR if r["name"] == best_name else BASE_COLOR for r in stage2_results]
    bars = ax1.bar(labels, vals, color=colors)
    ax1.set_ylabel("Validation RMSE (norm. torque)")
    ax1.set_title("Optimizer x Scheduler (purple = best)")
    ax1.set_ylim(0, max(vals) * 1.24)
    ax1.tick_params(axis="x", labelsize=8.5)
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, v,
            f"{v:.4f}", ha="center", va="bottom", fontsize=8.5
        )

    for r in stage2_results:
        opt = r["config"]["optimizer"].lower()
        sched = r["config"]["scheduler"].lower()
        val_mse = np.maximum(np.asarray(r["history"]["val_mse"]), 1e-12)
        ep = np.arange(1, len(val_mse) + 1)
        is_best = r["name"] == best_name
        label = f"{opt.upper()} + {sched}" + (" (best)" if is_best else "")
        ax2.semilogy(
            ep, val_mse,
            label=label,
            color=opt_colors.get(opt, "#525252"),
            linestyle=SCHED_LINESTYLES.get(sched, "-"),
            linewidth=2.5 if is_best else 1.4,
            alpha=1.0 if is_best else 0.85,
            zorder=5 if is_best else 2
        )

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation MSE (norm. torque²) — log scale")
    ax2.set_title("Convergence: Color = Optimizer, Style = Scheduler")
    ax2.legend(fontsize=8, ncol=2)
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
    b_va = ax.bar(x + w / 2, val_vals, width=w, color=val_colors, label="Validation (purple = best)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE (norm. torque)")
    ax.set_title("Regularization Sweep: Train (eval) vs Validation RMSE")
    ax.set_ylim(0, max(train_vals + val_vals) * 1.24)
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.3)

    for bars in (b_tr, b_va):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, v,
                f"{v:.4f}", ha="center", va="bottom", fontsize=7.5,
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
    ax1.axhline(test_mse, color="#187318", linestyle=":", linewidth=1.6, label=f"Test MSE ({test_mse:.5f})")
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
        ax2.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"Best epoch ({best_epoch})")
    ax2.axhline(test_mse, color="#187318", linestyle=":", linewidth=1.6, label=f"Test MSE ({test_mse:.5f})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE (norm. torque²)")
    ax2.set_title(f"Zoom: Epochs {z_ep[0]}–{z_ep[-1]}")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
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
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    b1 = ax.bar(
        x - w / 2, [baseline_val_rmse, baseline_test_rmse],
        width=w, color=BASE_COLOR, label=f"maze_train.py: {baseline_name}"
    )
    b2 = ax.bar(
        x + w / 2, [tuned_val_rmse, tuned_test_rmse],
        width=w, color=BEST_COLOR, label=f"maze_tune.py: {tuned_name}"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["Validation RMSE", "Test RMSE"])
    ax.set_ylabel("RMSE (norm. torque)")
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
    max_epochs = 150
    plateau_patience = 20
    cosine_patience = 25
    stability_seeds = [42, 123, 7]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    TUNE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    baseline_json_path = RESULTS_DIR / "experiment_results.json"
    target_arch, source_name = resolve_target_arch(baseline_json_path)
    base_act = target_arch["activation"]
    base_opt = target_arch["optimizer"]

    print(f"Device: {device} ({device_name})")
    print(f"Dataset: {DEFAULT_NPZ_PATH}")
    print(f"Target model ({source_name}): {arch_label(target_arch)} | opt={base_opt}")

    train_loader, val_loader, test_loader, stats = create_dataloaders(
        npz_path=DEFAULT_NPZ_PATH,
        batch_size=256,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=seed
    )
    X_train, y_train = loader_to_tensors(train_loader, device)
    X_val, y_val = loader_to_tensors(val_loader, device)
    X_test, y_test = loader_to_tensors(test_loader, device)

    input_dim = int(X_train.size(1))
    output_dim = int(y_train.size(1))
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

    print(
        f"Tensors loaded -> train: {X_train.size(0)}, val: {X_val.size(0)}, test: {X_test.size(0)} "
        f"(input_dim={input_dim}, output_dim={output_dim})"
    )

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

    # -------- Stage 1: Grid search lr x batch_size (best model fixed) --------
    lrs = [3e-4, 5e-4, 1e-3, 2e-3]
    batch_sizes = [256, 512, 1024]
    grid_rmse = np.zeros((len(lrs), len(batch_sizes)), dtype=np.float64)
    stage1_results = []

    for i, lr in enumerate(lrs):
        for j, bs in enumerate(batch_sizes):
            cfg = {
                **target_arch,
                "name": f"s1_{base_act}_lr{format_lr(lr)}_bs{bs}",
                "stage": "stage1_lr_bs_grid",
                "activation": base_act,
                "optimizer": base_opt,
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

    # -------- Stage 2: Optimizer x Scheduler (best arch & activation fixed) --------
    stage2_results = []
    for opt in ("adam", "adamw"):
        for sched in ("plateau", "cosine"):
            pat = plateau_patience if sched == "plateau" else cosine_patience
            cfg = {
                **target_arch,
                "name": f"s2_{base_act}_{opt}_{sched}_lr{format_lr(s1_lr)}_bs{s1_bs}",
                "stage": "stage2_opt_scheduler",
                "activation": base_act,
                "optimizer": opt,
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
    s2_opt = best_s2["config"]["optimizer"]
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
            **target_arch,
            "name": f"s3_{base_act}_{s2_opt}_{s2_sched}_wd{wd_str}_do{do_str}",
            "stage": "stage3_regularization",
            "activation": base_act,
            "optimizer": s2_opt,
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
    test_diag = compute_diagnostics(test_preds, test_targets, joint_names=joint_names)

    print(f"\n=== OVERALL BEST TUNED MODEL (seed={seed}): {best_res['name']} ===")
    print(
        f"Val  MSE={best_res['val_mse']:.5f} | RMSE={best_res['val_rmse']:.4f} | MAE={best_res['val_mae']:.4f}\n"
        f"Test MSE={test_metrics['mse']:.5f} | RMSE={test_metrics['rmse']:.4f} | "
        f"MAE={test_metrics['mae']:.4f} | Clipped RMSE={test_diag['clipped_rmse']:.4f}\n"
        f"R2 mean={test_diag['r2_mean']:.4f} (hips={test_diag['r2_hips_mean']:.4f}, "
        f"ankles={test_diag['r2_ankles_mean']:.4f}) | "
        f"p95={test_diag['p95_abs_err']:.4f} | p99={test_diag['p99_abs_err']:.4f} | "
        f"max={test_diag['max_abs_err']:.4f}"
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
        f"  -> Stability (mean ± std): "
        f"Val RMSE = {stability_summary['val_rmse_mean']:.4f} ± {stability_summary['val_rmse_std']:.4f} | "
        f"Test RMSE = {stability_summary['test_rmse_mean']:.4f} ± {stability_summary['test_rmse_std']:.4f}"
    )

    total_time_sec = round(time.perf_counter() - t_total_start, 2)

    # Save tuned checkpoint compatible with maze_train.load_walk_policy
    tuned_ckpt_path = CKPT_DIR / "best_walk_policy_tuned.pt"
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
        tuned_ckpt_path
    )

    # Compare against maze_train.py winner if available
    baseline_comparison = None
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
                "test_rmse_delta_pct": float((test_metrics["rmse"] - b_test_rmse) / b_test_rmse * 100.0),
            }
            save_baseline_vs_tuned_plot(
                b_val_rmse, b_test_rmse,
                best_res["val_rmse"], test_metrics["rmse"],
                b_name, best_res["name"],
                TUNE_RESULTS_DIR / "tune_baseline_vs_tuned.png"
            )
            print(
                f"\nComparison vs {b_name} (maze_train.py): "
                f"Val RMSE {b_val_rmse:.4f} -> {best_res['val_rmse']:.4f} "
                f"({baseline_comparison['val_rmse_delta_pct']:+.2f}%) | "
                f"Test RMSE {b_test_rmse:.4f} -> {test_metrics['rmse']:.4f} "
                f"({baseline_comparison['test_rmse_delta_pct']:+.2f}%)"
            )

    summary = {
        "device": str(device),
        "device_name": device_name,
        "seed": int(seed),
        "source_architecture": source_name,
        "target_arch": target_arch,
        "target_activation": base_act,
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

    save_grid_heatmap(
        lrs, batch_sizes, grid_rmse,
        f"Stage 1 Grid Search ({arch_label(target_arch)}) — Val RMSE",
        TUNE_RESULTS_DIR / "tune_grid_lr_bs.png"
    )
    save_optimizer_scheduler_plot(
        stage2_results, best_s2["name"],
        TUNE_RESULTS_DIR / "tune_optimizer_scheduler.png"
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
        TUNE_RESULTS_DIR / "tune_test_diagnostics.png", joint_names=joint_names
    )
    save_per_joint_scatter_plot(
        test_preds, test_targets, test_diag, best_res["name"],
        TUNE_RESULTS_DIR / "tune_test_per_joint_scatter.png", joint_names=joint_names
    )

    print(
        f"\nTotal tuning time: {total_time_sec:.1f}s\n"
        f"Saved:\n- {tuned_ckpt_path}\n- {summary_path}\n- All plots in {TUNE_RESULTS_DIR}"
    )


if __name__ == "__main__":
    main()