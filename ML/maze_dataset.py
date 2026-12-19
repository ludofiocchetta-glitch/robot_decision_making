import numpy as np

DATASET_PATH = "ML2026_ant_walk_dataset.npz"

"""Loading, episode-level splitting, and normalization for the ant-walk dataset."""

def load_dataset(path=DATASET_PATH):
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