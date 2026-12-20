import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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
    make_optimizer,
    save_per_joint_scatter_plot,
    save_test_diagnostics_plot,
    set_seed,
)

BEST_COLOR = "#4900bf"
BASE_COLOR = "#65b1e8"

# Fallback config from maze_train.py winner (overridden if experiment_results.json exists)
DEFAULT_BEST_TRAIN_CONFIG = {
    "name": "mlp_256x256_relu",
    "arch": "mlp",
    "hidden_dims": [256, 256],
    "hidden_dim": 0,
    "num_blocks": 0,
    "use_layernorm": False,
    "output_activation": "linear",
    "activation": "relu",
    "optimizer": "adam",
    "dropout": 0.0,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "grad_clip": None,
    "epochs": 60,
    "patience": 8,
    "batch_size": 256,
    "scheduler": "plateau"
}

# Fallback config from maze_tune.py winner (overridden if tuning_results.json exists)
DEFAULT_BEST_TUNE_CONFIG = {
    "name": "s3_relu_adamw_cosine_wd1e-3_do00",
    "arch": "mlp",
    "hidden_dims": [256, 256],
    "hidden_dim": 0,
    "num_blocks": 0,
    "use_layernorm": False,
    "output_activation": "linear",
    "activation": "relu",
    "optimizer": "adamw",
    "dropout": 0.0,
    "lr": 5e-4,
    "weight_decay": 1e-3,
    "grad_clip": None,
    "epochs": 150,
    "patience": 25,
    "batch_size": 256,
    "scheduler": "cosine"
}


def resolve_best_config(json_path: Path, fallback: dict) -> tuple[dict, str]:
    """Load exact winning config from a results JSON file, falling back to defaults."""
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        best_name = data.get("best_model")
        for exp in data.get("experiments", []):
            if exp.get("name") == best_name and "config" in exp:
                merged = {**fallback, **exp["config"]}
                merged["name"] = best_name
                return merged, f"loaded from {json_path.name}"
    return dict(fallback), "fallback default"


def loader_to_tensors(loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for xb, yb in loader:
        xs.append(xb)
        ys.append(yb)
    return (
        torch.cat(xs, dim=0).to(device=device, dtype=torch.float32),
        torch.cat(ys, dim=0).to(device=device, dtype=torch.float32)
    )


@torch.no_grad()
def evaluate_tensors(
    model: nn.Module, X: torch.Tensor, y: torch.Tensor, batch_size: int = 4096
) -> dict:
    model.eval()
    sq_err = 0.0
    abs_err = 0.0
    total = 0

    for i in range(0, X.size(0), batch_size):
        diff = model(X[i : i + batch_size]) - y[i : i + batch_size]
        sq_err += torch.sum(diff * diff).item()
        abs_err += torch.sum(torch.abs(diff)).item()
        total += diff.numel()

    mse = sq_err / total
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(abs_err / total)
    }


@torch.no_grad()
def predict_tensors(
    model: nn.Module, X: torch.Tensor, y: torch.Tensor, batch_size: int = 4096
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds = [model(X[i : i + batch_size]).cpu() for i in range(0, X.size(0), batch_size)]
    return torch.cat(preds, dim=0).numpy(), y.cpu().numpy()


def save_loss_plot(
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
    ax1.axvline(
        best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"Best epoch ({best_epoch})"
    )
    ax1.axhline(
        test_mse, color="#187318", linestyle=":", linewidth=1.6, label=f"Test MSE ({test_mse:.5f})"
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
            best_epoch, color="gray", linestyle="--", linewidth=1.2, label=f"Best epoch ({best_epoch})"
        )
    ax2.axhline(
        test_mse, color="#187318", linestyle=":", linewidth=1.6, label=f"Test MSE ({test_mse:.5f})"
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE (norm. torque²)")
    ax2.set_title(f"Zoom: Epochs {z_ep[0]}–{z_ep[-1]}")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_comparison_plot(train_summary: dict, tune_summary: dict, out_path: Path):
    base_val = train_summary["val_metrics"]["rmse"]
    base_test = train_summary["test_metrics"]["rmse"]
    tuned_val = tune_summary["val_metrics"]["rmse"]
    tuned_test = tune_summary["test_metrics"]["rmse"]

    x = np.arange(2)
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    b1 = ax.bar(
        x - w / 2,
        [base_val, base_test],
        width=w,
        color=BASE_COLOR,
        label=f"train best: {train_summary['config']['name']}"
    )
    b2 = ax.bar(
        x + w / 2,
        [tuned_val, tuned_test],
        width=w,
        color=BEST_COLOR,
        label=f"tune best: {tune_summary['config']['name']}"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["Validation RMSE", "Test RMSE"])
    ax.set_ylabel("RMSE (norm. torque)")
    ax.set_title("Best Train Policy vs Best Tuned Policy")
    ax.set_ylim(0, max(base_val, base_test, tuned_val, tuned_test) * 1.25)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=9
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_save_policy(
    label: str,
    config: dict,
    ckpt_filename: str,
    plot_prefix: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    mean_arr: np.ndarray,
    std_arr: np.ndarray,
    feature_names: list[str],
    joint_names: list[str],
    out_dir: Path,
    device: torch.device,
    only_successful_train: bool,
    seed: int
) -> dict:
    print(
        f"\n=== [{label}] {config['name']} ===\n"
        f"arch={config['arch']} | hidden={config.get('hidden_dims')} | "
        f"act={config['activation']} | opt={config['optimizer']} | "
        f"sched={config['scheduler']} | lr={config['lr']} | bs={config['batch_size']} | "
        f"wd={config['weight_decay']} | do={config['dropout']} | epochs={config['epochs']}"
    )

    set_seed(seed)
    input_dim = int(X_train.size(1))
    output_dim = int(y_train.size(1))
    model = build_model(config, input_dim=input_dim, output_dim=output_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = make_optimizer(model, config)

    lr = float(config["lr"])
    epochs = int(config["epochs"])
    bs = int(config["batch_size"])
    patience = int(config["patience"])
    scheduler_name = config["scheduler"].lower()
    grad_clip = config.get("grad_clip", None)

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
    total_elems = y_train.numel()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        train_mse_sum = 0.0

        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            xb, yb = X_train[idx], y_train[idx]

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()

            train_mse_sum += loss.item() * yb.numel()

        train_mse = train_mse_sum / total_elems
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

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(
                f"  Ep {epoch:03d}/{epochs} | train_mse={train_mse:.5f} | "
                f"val_mse={val_metrics['mse']:.5f} | val_mae={val_metrics['mae']:.4f} | "
                f"lr={lr_now:.1e}"
            )

        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (best={best_epoch})")
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = round(time.perf_counter() - t0, 2)

    model.load_state_dict(best_state)
    train_eval_metrics = evaluate_tensors(model, X_train, y_train)
    test_metrics = evaluate_tensors(model, X_test, y_test)
    test_preds, test_targets = predict_tensors(model, X_test, y_test)
    test_diag = compute_diagnostics(test_preds, test_targets, joint_names=joint_names)

    print(
        f"  -> Best epoch: {best_epoch}/{len(history['train_mse'])} ({train_time}s) | "
        f"Params={count_parameters(model)}\n"
        f"  -> Val  MSE={best_val['mse']:.5f} | RMSE={best_val['rmse']:.4f} | MAE={best_val['mae']:.4f}\n"
        f"  -> Test MSE={test_metrics['mse']:.5f} | RMSE={test_metrics['rmse']:.4f} | "
        f"MAE={test_metrics['mae']:.4f} | Clipped RMSE={test_diag['clipped_rmse']:.4f}\n"
        f"  -> R2 mean={test_diag['r2_mean']:.4f} (hips={test_diag['r2_hips_mean']:.4f}, "
        f"ankles={test_diag['r2_ankles_mean']:.4f}) | "
        f"p95={test_diag['p95_abs_err']:.4f} | p99={test_diag['p99_abs_err']:.4f} | "
        f"max={test_diag['max_abs_err']:.4f}"
    )

    ckpt_path = CKPT_DIR / ckpt_filename
    torch.save(
        {
            "model_state_dict": best_state,
            "config": config,
            "input_dim": input_dim,
            "output_dim": output_dim,
            "feature_names": feature_names,
            "action_names": joint_names,
            "mean": mean_arr.tolist(),
            "std": std_arr.tolist(),
            "val_metrics": best_val,
            "test_metrics": test_metrics,
            "test_diagnostics": test_diag,
            "train_time_sec": train_time,
            "best_epoch": int(best_epoch),
            "only_successful_train": only_successful_train,
            "seed": int(seed)
        },
        ckpt_path
    )

    save_loss_plot(
        history,
        best_epoch,
        test_metrics["mse"],
        f"Loss Curves — {config['name']}",
        out_dir / f"{plot_prefix}_training_curves.png"
    )
    save_test_diagnostics_plot(
        test_preds,
        test_targets,
        test_diag,
        config["name"],
        out_dir / f"{plot_prefix}_test_diagnostics.png",
        joint_names=joint_names
    )
    save_per_joint_scatter_plot(
        test_preds,
        test_targets,
        test_diag,
        config["name"],
        out_dir / f"{plot_prefix}_test_per_joint_scatter.png",
        joint_names=joint_names
    )

    return {
        "checkpoint": str(ckpt_path),
        "params": int(count_parameters(model)),
        "best_epoch": int(best_epoch),
        "epochs_trained": len(history["train_mse"]),
        "train_time_sec": train_time,
        "config": config,
        "train_eval_metrics": train_eval_metrics,
        "val_metrics": best_val,
        "test_metrics": test_metrics,
        "test_diagnostics": test_diag,
        "history": history
    }


def main():
    seed = 42
    only_successful_train = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = RESULTS_DIR / "best_policy"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cfg, train_src = resolve_best_config(
        RESULTS_DIR / "experiment_results.json", DEFAULT_BEST_TRAIN_CONFIG
    )
    tune_cfg, tune_src = resolve_best_config(
        RESULTS_DIR / "tuning" / "tuning_results.json", DEFAULT_BEST_TUNE_CONFIG
    )

    print(f"Device: {device}")
    print(f"Dataset: {DEFAULT_NPZ_PATH}")
    print(f"Best train config: {train_cfg['name']} ({train_src})")
    print(f"Best tune config:  {tune_cfg['name']} ({tune_src})")

    # Split 80/10/10 and training-only z-score normalization matching maze_train.py / maze_tune.py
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

    common_kwargs = dict(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mean_arr=mean_arr,
        std_arr=std_arr,
        feature_names=feature_names,
        joint_names=joint_names,
        out_dir=out_dir,
        device=device,
        only_successful_train=only_successful_train,
        seed=seed
    )

    train_summary = train_and_save_policy(
        label="BEST FROM TRAIN",
        config=train_cfg,
        ckpt_filename="best_walk_policy.pt",
        plot_prefix="best_walk",
        **common_kwargs
    )

    tune_summary = train_and_save_policy(
        label="BEST FROM TUNE",
        config=tune_cfg,
        ckpt_filename="best_walk_tune_policy.pt",
        plot_prefix="best_walk_tune",
        **common_kwargs
    )

    val_delta_pct = (
        (tune_summary["val_metrics"]["rmse"] - train_summary["val_metrics"]["rmse"])
        / train_summary["val_metrics"]["rmse"]
        * 100.0
    )
    test_delta_pct = (
        (tune_summary["test_metrics"]["rmse"] - train_summary["test_metrics"]["rmse"])
        / train_summary["test_metrics"]["rmse"]
        * 100.0
    )
    comparison = {
        "train_best_model": train_cfg["name"],
        "tune_best_model": tune_cfg["name"],
        "val_rmse_delta_pct": float(val_delta_pct),
        "test_rmse_delta_pct": float(test_delta_pct)
    }

    print(
        f"\n=== COMPARISON ===\n"
        f"Val  RMSE: {train_summary['val_metrics']['rmse']:.4f} -> "
        f"{tune_summary['val_metrics']['rmse']:.4f} ({val_delta_pct:+.2f}%)\n"
        f"Test RMSE: {train_summary['test_metrics']['rmse']:.4f} -> "
        f"{tune_summary['test_metrics']['rmse']:.4f} ({test_delta_pct:+.2f}%)"
    )

    save_comparison_plot(
        train_summary, tune_summary, out_dir / "best_policy_comparison.png"
    )

    json_path = out_dir / "best_policy_results.json"
    summary = {
        "device": str(device),
        "only_successful_train": only_successful_train,
        "seed": seed,
        "comparison": comparison,
        "train_best": train_summary,
        "tune_best": tune_summary
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nSaved:\n"
        f"- {train_summary['checkpoint']}\n"
        f"- {tune_summary['checkpoint']}\n"
        f"- {json_path}\n"
        f"- plots in {out_dir}"
    )


if __name__ == "__main__":
    main()