"""PyTorch data loaders for the cached prefill features."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .settings import BATCH_SIZE


class CacheDataset(Dataset):
    def __init__(self, run_dir, samples, indices):
        self.indices = list(indices)
        self.samples = samples
        # Read-only memory mapping; safe to recreate if Colab restarts.
        self.hidden = np.load(run_dir / "hidden.npy", mmap_mode="r")
        self.segment = np.load(run_dir / "segment.npy", mmap_mode="r")
        self.mask = np.load(run_dir / "mask.npy", mmap_mode="r")
        self.last = np.load(run_dir / "last.npy", mmap_mode="r")
        self.mean = np.load(run_dir / "mean.npy", mmap_mode="r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = self.indices[j]
        r = self.samples.iloc[i]
        return {
            "hidden": torch.from_numpy(np.array(self.hidden[i], dtype=np.float32)),
            "segment": torch.from_numpy(np.array(self.segment[i], dtype=np.int64)),
            "mask": torch.from_numpy(np.array(self.mask[i], dtype=np.bool_)),
            "last": torch.from_numpy(np.array(self.last[i], dtype=np.float32)),
            "mean": torch.from_numpy(np.array(self.mean[i], dtype=np.float32)),
            "yE": torch.tensor(float(r.y_exist), dtype=torch.float32),
            "yB": torch.tensor(float(r.y_breach), dtype=torch.float32),
            "sample_idx": torch.tensor(i, dtype=torch.long),
        }


def get_loader(run_dir, samples, split, shuffle=False):
    idx = samples.index[samples.split == split].tolist()
    return DataLoader(
        CacheDataset(run_dir, samples, idx),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
    )
