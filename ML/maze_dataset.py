from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_NPZ_PATH = Path(__file__).resolve().parent / "ML2026_ant_walk_dataset.npz"
DATASET_PATH = str(DEFAULT_NPZ_PATH)

"""Loading, episode-level splitting, and normalization for the ant-walk dataset."""


def load_dataset(path=DEFAULT_NPZ_PATH):
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def split_episodes(dataset, val=0.15, test=0.15, seed=0, success_only=False):
    """Split *episodes* (not individual steps) into train/val/test to prevent data leakage.
    When success_only=True, failed episodes are removed from the training split only."""
    if not (0 <= val < 1 and 0 <= test < 1 and val + test < 1):
        raise ValueError(f"Invalid split fractions: val={val}, test={test}")

    n_ep = len(dataset["episode_length"])
    ep_ids = np.unique(dataset["episode"])
    if not np.all((ep_ids >= 0) & (ep_ids < n_ep)):
        raise ValueError("IDs in 'episode' must be within 0..len(episode_length)-1")

    ids = np.random.default_rng(seed).permutation(n_ep)
    n_val, n_test = int(n_ep * val), int(n_ep * test)
    split = {
        "train": ids[n_val + n_test:],
        "val": ids[:n_val],
        "test": ids[n_val:n_val + n_test],
    }
    if success_only:
        success = np.asarray(dataset["episode_success"], dtype=bool)
        split["train"] = split["train"][success[split["train"]]]
    return split


def get_xy(dataset, episodes, dtype=np.float32):
    rows = np.isin(dataset["episode"], episodes)
    return (
        dataset["observations"][rows].astype(dtype, copy=False),
        dataset["actions"][rows].astype(dtype, copy=False),
    )


class Standardizer:
    """Z-score normalization fitted on the training set only."""

    def __init__(self, x, eps=1e-6):
        x64 = np.asarray(x, dtype=np.float64)
        self.mean = x64.mean(0).astype(np.float32)
        std = x64.std(0)
        self.std = np.where(std < eps, 1.0, std).astype(np.float32)

    def __call__(self, x):
        return ((np.asarray(x, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def inverse(self, x):
        return (np.asarray(x, dtype=np.float32) * self.std + self.mean).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d):
        obj = cls.__new__(cls)
        obj.mean = np.asarray(d["mean"], dtype=np.float32)
        obj.std = np.asarray(d["std"], dtype=np.float32)
        return obj


def _decode_names(arr) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr]


def create_dataloaders(
    npz_path=DEFAULT_NPZ_PATH,
    batch_size: int = 256,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    only_successful_train: bool = False,
    seed: int = 42,
):
    """Build episode-split PyTorch DataLoaders and training-only z-score stats."""
    test_ratio = round(1.0 - train_ratio - val_ratio, 10)
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and test_ratio > 0.0):
        raise ValueError(
            f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}, "
            f"implied test_ratio={test_ratio}"
        )

    dataset = load_dataset(npz_path)
    split = split_episodes(
        dataset,
        val=val_ratio,
        test=test_ratio,
        seed=seed,
        success_only=only_successful_train,
    )

    X_train, y_train = get_xy(dataset, split["train"])
    X_val, y_val = get_xy(dataset, split["val"])
    X_test, y_test = get_xy(dataset, split["test"])

    scaler = Standardizer(X_train)
    X_train = scaler(X_train)
    X_val = scaler(X_val)
    X_test = scaler(X_test)

    train_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=train_gen,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=batch_size,
        shuffle=False,
    )

    stats = {
        "mean": scaler.mean,
        "std": scaler.std,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_train_episodes": int(len(split["train"])),
        "n_val_episodes": int(len(split["val"])),
        "n_test_episodes": int(len(split["test"])),
    }
    if "feature_names" in dataset:
        stats["feature_names"] = _decode_names(dataset["feature_names"])
    if "action_names" in dataset:
        stats["action_names"] = _decode_names(dataset["action_names"])

    return train_loader, val_loader, test_loader, stats