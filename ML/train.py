import copy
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
    raise ValueError(f"attivation not supported: {name}")


class PushMLP(nn.Module):
    """regression MLP: state (6) -> wheels velocity (2)."""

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

        # exit layer linear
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
    history = {"train_mse": [], "val_mse": [], "val_mae": []}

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
        scheduler.step(val_metrics["mse"])

        history["train_mse"].append(float(train_mse))
        history["val_mse"].append(val_metrics["mse"])
        history["val_mae"].append(val_metrics["mae"])

        if val_metrics["mse"] < best_val["mse"] - 1e-6:
            best_val = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 10 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"  Ep {epoch:02d}/{config['epochs']} | "
                f"train_mse={train_mse:.4f} | val_mse={val_metrics['mse']:.4f} | "
                f"val_mae={val_metrics['mae']:.4f} | lr={lr_now:.1e}"
            )

        if epochs_no_improve >= config["patience"]:
            print(f"Early stopping at epoch{epoch} (best={best_epoch})")
            break

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    result = {
        "name": config["name"],
        "config": config,
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "epochs_trained": len(history["train_mse"]),
        "train_time_sec": round(train_time, 2),
        "val_mse": best_val["mse"],
        "val_rmse": best_val["rmse"],
        "val_mae": best_val["mae"]
    }
    return model, best_state, history, result


def save_loss_plot(history: dict, title: str, out_path: Path):
    epochs = range(1, len(history["train_mse"]) + 1)
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, history["train_mse"], label="Train MSE")
    plt.plot(epochs, history["val_mse"], label="Validation MSE")
    plt.xlabel("Epoca")
    plt.ylabel("MSE (rad²/s²)")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_comparison_plot(results: list[dict], out_path: Path):
    names = [r["name"] for r in results]
    val_rmses = [r["val_rmse"] for r in results]

    plt.figure(figsize=(9, 4.5))
    plt.bar(names, val_rmses)
    plt.ylabel("Validation RMSE (rad/s)")
    plt.title("Confronto configurazioni (Validation RMSE)")
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def load_push_policy(checkpoint_path: str | Path, device: str = "cpu"):
    """Helper for load the model, mean and std passed to PushController."""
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
        # linear baseline for demostrate the non-linear utility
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
        },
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
            f"MAE={res['val_mae']:.4f} | Tempo={res['train_time_sec']}s | Params={res['params']}"
        )
        all_results.append(res)

        if best_overall is None or res["val_mse"] < best_overall[0]:
            best_overall = (res["val_mse"], res, state_dict, model, history)

    _, best_res, best_state, best_model, best_history = best_overall

    # final evaluation on the test set done only on the win model
    test_metrics = evaluate(best_model, test_loader, nn.MSELoss(), device)
    print(f"\n=== best model: {best_res['name']} ===")
    print(
        f"Test MSE={test_metrics['mse']:.4f} | "
        f"RMSE={test_metrics['rmse']:.4f} rad/s | "
        f"MAE={test_metrics['mae']:.4f} rad/s"
    )

    # saved checkpoint 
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
        "experiments": all_results
    }
    summary_path = RESULTS_DIR / "experiment_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_loss_plot(
        best_history,
        f"Curve di loss - {best_res['name']}",
        RESULTS_DIR / "best_training_curves.png"
    )
    save_comparison_plot(all_results, RESULTS_DIR / "model_comparison.png")

    print(f"\nsaved:\n- {ckpt_path}\n- {summary_path}")


if __name__ == "__main__":
    main()