import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

DEFAULT_NPZ_PATH = Path(__file__).resolve().parent / "push_dataset.npz"

class PushDataset(Dataset):
    def __init__(self, observations: np.ndarray, actions: np.ndarray, mean: np.ndarray, std: np.ndarray):
        # Z-score normalization on training set
        norm_obs = (observations - mean) / (std + 1e-8)
        self.X = torch.tensor(norm_obs, dtype=torch.float32)
        self.y = torch.tensor(actions, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_dataloaders(
    npz_path: str | Path = DEFAULT_NPZ_PATH,
    batch_size: int = 256,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    only_successful_train: bool = True,
    seed: int = 42
):
    data = dict(np.load(npz_path))

    obs = data["observations"]       # (N, 6)
    actions = data["actions"]        # (N, 2)
    episodes = data["episode"]       # (N)
    ep_success = data["episode_success"].astype(bool)  # (1000)

    unique_episodes = np.unique(episodes)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_episodes)

    n_total = len(unique_episodes)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_eps = unique_episodes[:n_train]
    val_eps = unique_episodes[n_train : n_train + n_val]
    test_eps = unique_episodes[n_train + n_val :]

    # filter failed episodes only from training set
    if only_successful_train:
        train_eps = train_eps[ep_success[train_eps]]

    train_mask = np.isin(episodes, train_eps)
    val_mask = np.isin(episodes, val_eps)
    test_mask = np.isin(episodes, test_eps)

    X_train, y_train = obs[train_mask], actions[train_mask]
    X_val, y_val = obs[val_mask], actions[val_mask]
    X_test, y_test = obs[test_mask], actions[test_mask]

    # stats only on train set (for inference in MuJoCo)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    train_ds = PushDataset(X_train, y_train, mean, std)
    val_ds = PushDataset(X_val, y_val, mean, std)
    test_ds = PushDataset(X_test, y_test, mean, std)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    stats = {"mean": mean, "std": std}
    return train_loader, val_loader, test_loader, stats

if __name__ == "__main__":
    train_loader, val_loader, test_loader, stats = create_dataloaders()
    xb, yb = next(iter(train_loader))
    print("Batch X:", xb.shape, "Batch y:", yb.shape)
    print("Mean:", stats["mean"], "Std:", stats["std"])