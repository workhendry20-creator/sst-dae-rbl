"""Post-evaluation diagnostics: PSNR bar, multi-sample error grid, residual histogram.

Usage: PYTHONPATH=. python src/diagnostics.py [--npz-path ...] [--ckpt-path ...]
       [--metrics-json ...] [--fig-dir ...] [--n-samples 4]
"""
import argparse
import inspect
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import src.model as model_module


def _as_2d_hw(arr) -> np.ndarray:
    a = np.squeeze(np.asarray(arr))
    if a.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) after squeeze, got {a.shape}")
    return a


def _to_nchw(batch, device) -> torch.Tensor:
    x = torch.as_tensor(np.asarray(batch)).float()
    if x.ndim == 2:
        x = x[None, None]
    elif x.ndim == 3:
        x = x[:, None]
    elif x.ndim == 4 and x.shape[1] != 1 and x.shape[-1] == 1:
        x = x.permute(0, 3, 1, 2)
    while x.ndim > 4:
        x = x.squeeze(1)
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"Cannot convert to (B,1,H,W): {tuple(x.shape)}")
    return x.contiguous().to(device)


def _find_model_class():
    for name, cls in inspect.getmembers(model_module, inspect.isclass):
        if issubclass(cls, nn.Module) and cls.__module__ == model_module.__name__:
            return cls
    raise RuntimeError("No nn.Module subclass found in src/model.py")


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ("model_state_dict", "state_dict"):
            if k in ckpt:
                return ckpt[k]
    return ckpt


def load_model(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cls = _find_model_class()
    params = inspect.signature(cls.__init__).parameters
    kwargs = {}
    if "latent_dim" in params and isinstance(ckpt, dict) and "latent_dim" in ckpt:
        kwargs["latent_dim"] = int(ckpt["latent_dim"])
    model = cls(**kwargs).to(device)
    model.load_state_dict(_extract_state_dict(ckpt))
    model.eval()
    return model


def load_test(npz_path: str):
    with np.load(npz_path) as d:
        return d["te_noisy"], d["te_clean"], d["te_mask"]


@torch.no_grad()
def reconstruct(model, noisy, device, bs: int = 128) -> np.ndarray:
    out = []
    for i in range(0, len(noisy), bs):
        r = model(_to_nchw(noisy[i:i + bs], device))
        r = r[0] if isinstance(r, (tuple, list)) else r
        out.append(r[:, 0].cpu().numpy())
    return np.concatenate(out, axis=0)


def plot_psnr_bar(metrics: dict, path: Path):
    noisy = metrics["noisy_psnr_mean"]
    gauss = metrics["gaussian_baseline_psnr_mean"]
    dae = metrics["dae_recon_psnr_mean"]
    d_n, d_g = dae - noisy, dae - gauss
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(["Noisy", "Gaussian", "Conv-DAE"], [noisy, gauss, dae],
                  color=["#999999", "#4C78A8", "#E45756"])
    for b, v in zip(bars, [noisy, gauss, dae]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    ax.set_ylabel("Masked PSNR (dB)")
    ax.set_title(f"Conv-DAE vs Noisy: {d_n:+.2f} dB | vs Gaussian: {d_g:+.2f} dB")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return {"delta_vs_noisy": d_n, "delta_vs_gaussian": d_g}


def plot_error_grid(clean, recon, mask, path: Path, n: int = 4):
    n = min(n, len(clean))
    idx = np.linspace(0, len(clean) - 1, n).astype(int)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.2 * n), squeeze=False)
    for r, i in enumerate(idx):
        c, p = _as_2d_hw(clean[i]), _as_2d_hw(recon[i])
        land = _as_2d_hw(mask[i]) < 0.5
        err = np.abs(p - c)
        panels = [(c, "Clean (Ocean)", dict(vmin=0, vmax=1)),
                  (p, "Conv-DAE Recon", dict(vmin=0, vmax=1)),
                  (err, "|Recon - Clean|", dict(cmap="magma", vmin=0, vmax=max(float(err[~land].max()) if (~land).any() else 1e-6, 1e-6)))]
        for j, (a, t, kw) in enumerate(panels):
            im = axes[r, j].imshow(np.ma.masked_array(a, mask=land), **kw)
            axes[r, j].set_title(f"{t} #{i}")
            axes[r, j].axis("off")
            if j == 2:
                fig.colorbar(im, ax=axes[r, j], fraction=0.046)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_residual_hist(clean, recon, mask, path: Path):
    res = np.concatenate([
        (_as_2d_hw(recon[i]) - _as_2d_hw(clean[i]))[_as_2d_hw(mask[i]) > 0.5]
        for i in range(len(clean))
    ])
    stats = {"mean": float(res.mean()), "std": float(res.std()), "median": float(np.median(res))}
    plt.figure(figsize=(7, 4.5))
    plt.hist(res, bins=100, color="#4C78A8", alpha=0.85)
    for k, ls in (("mean", "--"), ("median", ":")):
        plt.axvline(stats[k], color="red", ls=ls, label=f"{k}={stats[k]:.4f}")
    plt.title(f"Ocean residual (Recon - Clean), std={stats['std']:.4f}")
    plt.xlabel("Residual")
    plt.ylabel("Pixels")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-path", default="data/processed/sst_patches_64_sigma0.08.npz")
    ap.add_argument("--ckpt-path", default="outputs/checkpoints/best_dae.pt")
    ap.add_argument("--metrics-json", default="outputs/checkpoints/metrics_test.json")
    ap.add_argument("--fig-dir", default="outputs/figures")
    ap.add_argument("--n-samples", type=int, default=4)
    a = ap.parse_args()

    fig_dir = Path(a.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(a.metrics_json) as f:
        metrics = json.load(f)
    deltas = plot_psnr_bar(metrics, fig_dir / "psnr_comparison_bar.png")

    noisy, clean, mask = load_test(a.npz_path)
    recon = reconstruct(load_model(a.ckpt_path, device), noisy, device)
    plot_error_grid(clean, recon, mask, fig_dir / "error_grid_multisample.png", a.n_samples)
    stats = plot_residual_hist(clean, recon, mask, fig_dir / "residual_histogram.png")
    print(json.dumps({"psnr_deltas": deltas, "residual": stats}, indent=2))


if __name__ == "__main__":
    main()
