"""Read the original CsiNet files and COST2100 Fixed in their stored row order."""

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat


def _read(path: Path, key: str) -> np.ndarray:
    data = loadmat(path, variable_names=[key])
    if key not in data:
        raise ValueError(f"Missing {key} in {path}")
    return data[key]


def load_ht(root: Path, scenario: str, split: str) -> torch.Tensor:
    """Real and imaginary channels are stored consecutively, both centered at 0.5."""
    if scenario not in ("in", "out") or split not in ("train", "val", "test"):
        raise ValueError("Expected in/out and train/val/test")
    path = root / f"DATA_H{split}{scenario}.mat"
    ht = _read(path, "HT")
    if ht.ndim != 2 or ht.shape[1] != 2048 or not len(ht) or np.iscomplexobj(ht):
        raise ValueError(f"Expected a real N x 2048 HT matrix in {path}, got {ht.shape}")
    x = np.ascontiguousarray(ht, dtype=np.float32).reshape(-1, 2, 32, 32)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite HT in {path}")
    return torch.from_numpy(x)


def load_test(root: Path, scenario: str) -> tuple[torch.Tensor, torch.Tensor]:
    x = load_ht(root, scenario, "test")
    path = root / f"DATA_HtestF{scenario}_all.mat"
    hf = _read(path, "HF_all")
    if hf.shape != (len(x), 4000) or not np.iscomplexobj(hf) or not np.isfinite(hf).all():
        raise ValueError(f"Expected {len(x)} x 4000 complex HF_all in {path}, got {hf.shape}")
    hf = np.ascontiguousarray(hf, dtype=np.complex64).reshape(-1, 32, 125)
    return x, torch.from_numpy(hf)
