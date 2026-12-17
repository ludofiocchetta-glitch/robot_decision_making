import json
import time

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
    save_loss_plot,
    save_test_diagnostics_plot,
    set_seed
)

# optimal configuration from tune.py
BEST_CONFIG = {
    "name": "s3_relu_cosine_wd1e-5_do00",
    "hidden_dims": [128, 128],
    "activation": "relu",
    "dropout": 0.0,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "epochs": 150,
    "patience": 25,
    "batch_size": 256,
    "scheduler": "cosine"
}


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
    return {"mse": float(mse), "rmse": float(np.sqrt(mse)), "mae": float(abs_err / total)}


@torch.no_grad()
def predict_tensors(
    model: nn.Module, X: torch.Tensor, y: torch.Tensor, batch_size: int = 4096
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds = [model(X[i : i + batch_size]).cpu() for i in range(0, X.size(0), batch_size)]
    return torch.cat(preds, dim=0).numpy(), y.cpu().numpy()


def main():
    seed = 42
    only_successful_train = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = RESULTS_DIR / "best_policy"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # split 80/10/10 and normalization of train.py and tune.py
    train_loader, val_loader, test_loader, stats = create_dataloaders(
        npz_path=DEFAULT_NPZ_PATH,
        batch_size=BEST_CONFIG["batch_size"],
        train_ratio=0.8,
        val_ratio=0.1,
        only_successful_train=only_successful_train,
        seed=seed
    )
    X_train, y_train = loader_to_tensors(train_loader, device)
    X_val, y_val = loader_to_tensors(val_loader, device)
    X_test, y_test = loader_to_tensors(test_loader, device)

    set_seed(seed)
    model = PushMLP(
        input_dim=6,
        output_dim=2,
        hidden_dims=tuple(BEST_CONFIG["hidden_dims"]),
        activation=BEST_CONFIG["activation"],
        dropout=BEST_CONFIG["dropout"]
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=BEST_CONFIG["lr"],
        weight_decay=BEST_CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=BEST_CONFIG["epochs"],
        eta_min=BEST_CONFIG["lr"] * 1e-2
    )

    best_val = {"mse": float("inf"), "rmse": float("inf"), "mae": float("inf")}
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0
    history = {"train_mse": [], "val_mse": [], "val_mae": [], "lr": []}

    n_train = X_train.size(0)
    bs = BEST_CONFIG["batch_size"]
    epochs = BEST_CONFIG["epochs"]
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
            optimizer.step()

            train_mse_sum += loss.item() * yb.numel()

        train_mse = train_mse_sum / total_elems
        val_metrics = evaluate_tensors(model, X_val, y_val)
        lr_now = float(optimizer.param_groups[0]["lr"])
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
                f"Ep {epoch:03d}/{epochs} | train_mse={train_mse:.5f} | "
                f"val_mse={val_metrics['mse']:.5f} | val_mae={val_metrics['mae']:.4f} | lr={lr_now:.1e}"
            )

        if epochs_no_improve >= BEST_CONFIG["patience"]:
            print(f"Early stopping at epoch {epoch} (best={best_epoch})")
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = round(time.perf_counter() - t0, 2)

    # load the best weights and evaluate
    model.load_state_dict(best_state)
    train_eval_metrics = evaluate_tensors(model, X_train, y_train)
    test_metrics = evaluate_tensors(model, X_test, y_test)
    test_preds, test_targets = predict_tensors(model, X_test, y_test)
    test_diag = compute_diagnostics(test_preds, test_targets)

    print(
        f"\nBest epoch: {best_epoch}/{len(history['train_mse'])} ({train_time}s)\n"
        f"Val  MSE={best_val['mse']:.5f} | RMSE={best_val['rmse']:.4f} | MAE={best_val['mae']:.4f}\n"
        f"Test MSE={test_metrics['mse']:.5f} | RMSE={test_metrics['rmse']:.4f} rad/s | MAE={test_metrics['mae']:.4f} rad/s\n"
        f"R2(left)={test_diag['r2_left']:.4f} | R2(right)={test_diag['r2_right']:.4f} | "
        f"p95={test_diag['p95_abs_err']:.4f} | p99={test_diag['p99_abs_err']:.4f} | max={test_diag['max_abs_err']:.4f}"
    )

    # Checkpoint for MuJoCo 
    ckpt_path = CKPT_DIR / "best_push_policy_tuned.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "config": BEST_CONFIG,
            "mean": np.asarray(stats["mean"], dtype=np.float32).tolist(),
            "std": np.asarray(stats["std"], dtype=np.float32).tolist(),
            "val_metrics": best_val,
            "test_metrics": test_metrics,
            "test_diagnostics": test_diag,
            "train_time_sec": train_time,
            "best_epoch": int(best_epoch),
            "only_successful_train": only_successful_train,
            "seed": seed
        },
        ckpt_path
    )

    # JSON with evaluations
    json_path = out_dir / "best_policy_results.json"
    summary = {
        "device": str(device),
        "only_successful_train": only_successful_train,
        "seed": seed,
        "params": int(count_parameters(model)),
        "best_epoch": int(best_epoch),
        "epochs_trained": len(history["train_mse"]),
        "train_time_sec": train_time,
        "config": BEST_CONFIG,
        "train_eval_metrics": train_eval_metrics,
        "val_metrics": best_val,
        "test_metrics": test_metrics,
        "test_diagnostics": test_diag,
        "history": history
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # plots
    save_loss_plot(
        history,
        best_epoch,
        test_metrics["mse"],
        f"Loss Curves — {BEST_CONFIG['name']}",
        out_dir / "best_training_curves.png",
    )
    save_test_diagnostics_plot(
        test_preds,
        test_targets,
        test_diag,
        BEST_CONFIG["name"],
        out_dir / "best_test_diagnostics.png",
    )

    print(f"\nSaved:\n- {ckpt_path}\n- {json_path}\n- plots in {out_dir}")


if __name__ == "__main__":
    main()