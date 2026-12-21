from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

REQUIRED_KEYS = [
    "tr_clean", "tr_noisy", "tr_mask",
    "va_clean", "va_noisy", "va_mask",
    "te_clean", "te_noisy", "te_mask",
]


def _to_float_or_none(arr: np.ndarray):
    arr = np.asarray(arr)
    if arr.size == 0:
        return None
    if arr.ndim == 0 or arr.size == 1:
        return float(arr.reshape(-1)[0])
    return float(np.mean(arr))


def ensure_nchw(arr: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.asarray(arr)).float()
    while t.ndim > 4 and t.shape[1] == 1:
        t = t.squeeze(1)
    if t.ndim == 3:
        t = t.unsqueeze(1)
    if t.ndim != 4:
        raise ValueError(f"Expected 3D/4D/5D(singleton-ch) array, got shape {tuple(t.shape)}")
    return t


class SSTPatchDataset(Dataset):
    def __init__(self, noisy: np.ndarray, clean: np.ndarray, mask: np.ndarray):
        self.noisy = ensure_nchw(noisy)
        self.clean = ensure_nchw(clean)
        self.mask = ensure_nchw(mask)

    def __len__(self) -> int:
        return self.clean.shape[0]

    def __getitem__(self, idx: int):
        return self.noisy[idx], self.clean[idx], self.mask[idx]


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = (mask > 0.5).float()
    denom = valid.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * valid).sum() / denom


def load_sst_splits(npz_path: str):
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"File .npz tidak ditemukan: {path}")

    with np.load(path) as data:
        missing = [k for k in REQUIRED_KEYS if k not in data.files]
        if missing:
            raise KeyError(f"Key .npz kurang: {missing}. Tersedia: {data.files}")

        meta = {
            "min_val": _to_float_or_none(data["min_val"]) if "min_val" in data.files else None,
            "max_val": _to_float_or_none(data["max_val"]) if "max_val" in data.files else None,
            "tr_mask_mean": float(np.mean(data["tr_mask"])),
            "va_mask_mean": float(np.mean(data["va_mask"])),
            "te_mask_mean": float(np.mean(data["te_mask"])),
        }

        splits = {
            "train": SSTPatchDataset(data["tr_noisy"], data["tr_clean"], data["tr_mask"]),
            "val": SSTPatchDataset(data["va_noisy"], data["va_clean"], data["va_mask"]),
            "test": (
                np.array(data["te_noisy"], copy=True),
                np.array(data["te_clean"], copy=True),
                np.array(data["te_mask"], copy=True),
            ),
        }
    return splits, meta
