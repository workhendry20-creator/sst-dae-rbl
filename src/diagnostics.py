"""Complete post-evaluation diagnostics for sst-dae-rbl.

Usage: PYTHONPATH=. python src/diagnostics.py [--npz-path P] [--ckpt-path P]
       [--metrics-json P] [--history-json P] [--out-json-dir D] [--fig-dir D]
       [--n-samples 4]

Outputs (fig-dir): psnr_comparison_bar, error_grid_multisample, residual_histogram,
loss_curve_log (if history.json), error_grid_uniform, psnr_vs_ocean_ratio.
Outputs (out-json-dir): summary_table.md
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
from scipy.ndimage import gaussian_filter

import src.model as model_module

_ALIASES = {
    "noisy_psnr_mean": ["noisy_psnr", "psnr_noisy", "noisy"],
    "gaussian_baseline_psnr_mean": ["gaussian_psnr_mean", "gaussian_psnr", "psnr_gaussian"],
    "dae_recon_psnr_mean": ["dae_psnr_mean", "dae_psnr", "recon_psnr_mean", "recon_psnr", "psnr_dae"],
}


# ---------- shape helpers ----------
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


def _psnr(pred, target, mask, data_range=1.0) -> float:
    valid = _as_2d_hw(mask) > 0.5
    if not valid.any():
        return float("nan")
    mse = float(np.mean((_as_2d_hw(pred)[valid] - _as_2d_hw(target)[valid]) ** 2))
    return 99.0 if mse <= 1e-12 else float(-10.0 * np.log10(mse / data_range ** 2))


# ---------- loading ----------
def load_metrics(path) -> dict:
    with open(path) as f:
        raw = json.load(f)
    m = dict(raw)
    for key, alts in _ALIASES.items():
        if m.get(key) is None:
            for a in alts:
                if isinstance(raw.get(a), (int, float)):
                    m[key] = float(raw[a])
                    break
    n, g, d = (m.get(k) for k in _ALIASES)
    if m.get("psnr_gain_vs_noisy") is None and None not in (d, n):
        m["psnr_gain_vs_noisy"] = d - n
    if m.get("psnr_gain_vs_gaussian") is None and None not in (d, g):
        m["psnr_gain_vs_gaussian"] = d - g
    m.setdefault("ckpt_epoch", None)
    m.setdefault("best_val_loss", None)
    if not isinstance(m.get("meta"), dict):
        m["meta"] = {}
    return m


def _find_model_class():
    for _, cls in inspect.getmembers(model_module, inspect.isclass):
        if issubclass(cls, nn.Module) and cls.__module__ == model_module.__name__:
            return cls
    raise RuntimeError("No nn.Module subclass found in src/model.py")


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ("model_state_dict", "state_dict"):
            if isinstance(ckpt.get(k), dict):
                return ckpt[k]
    return ckpt


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cls = _find_model_class()
    kwargs = {}
    if "latent_dim" in inspect.signature(cls.__init__).parameters and isinstance(ckpt, dict) \
            and "latent_dim" in ckpt:
        kwargs["latent_dim"] = int(ckpt["latent_dim"])
    model = cls(**kwargs).to(device)
    model.load_state_dict(_extract_state_dict(ckpt))
    return model.eval()


def _split_to_triplet(test):
    """Accept dict / tuple / list / dataset-like -> (noisy, clean, mask) numpy arrays."""
    if isinstance(test, dict):
        g = lambda *ks: next(test[k] for k in ks if k in test)
        t = (g("noisy", "te_noisy"), g("clean", "te_clean"), g("mask", "te_mask"))
    elif isinstance(test, (tuple, list)) and len(test) >= 3:
        t = tuple(test[:3])
    elif all(hasattr(test, k) for k in ("noisy", "clean", "mask")):
        t = (test.noisy, test.clean, test.mask)
    else:
        raise TypeError(f"Unsupported test split type: {type(test)}")
    return tuple(x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x) for x in t)


def load_test(npz_path):
    try:
        from src.dataset import load_sst_splits
        splits, _ = load_sst_splits(npz_path)
        sp = splits[0] if isinstance(splits, (tuple, list)) else splits
        test = sp["test"] if isinstance(sp, dict) else sp
        return _split_to_triplet(test)
    except Exception:
        with np.load(npz_path) as d:
            return d["te_noisy"], d["te_clean"], d["te_mask"]


@torch.no_grad()
def reconstruct(model, noisy, device, bs=128) -> np.ndarray:
    out = []
    for i in range(0, len(noisy), bs):
        r = model(_to_nchw(noisy[i:i + bs], device))
        r = r[0] if isinstance(r, (tuple, list)) else r
        out.append(r[:, 0].cpu().numpy())
    return np.concatenate(out, axis=0)


# ---------- plots ----------
def plot_psnr_bar(m, path):
    vals = [m.get(k) for k in _ALIASES]
    if None in vals:
        return None
    n, g, d = vals
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(["Noisy", "Gaussian", "Conv-DAE"], vals, color=["#999999", "#4C78A8", "#E45756"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    ax.set_ylabel("Masked PSNR (dB)")
    ax.set_title(f"Conv-DAE vs Noisy: {d - n:+.2f} dB | vs Gaussian: {d - g:+.2f} dB")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return {"delta_vs_noisy": d - n, "delta_vs_gaussian": d - g}


def plot_error_grid(clean, recon, mask, path, n=4):
    n = min(n, len(clean))
    idx = np.linspace(0, len(clean) - 1, n).astype(int)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.2 * n), squeeze=False)
    for r, i in enumerate(idx):
        c, p = _as_2d_hw(clean[i]), _as_2d_hw(recon[i])
        land = _as_2d_hw(mask[i]) < 0.5
        err = np.abs(p - c)
        emax = max(float(err[~land].max()) if (~land).any() else 0.0, 1e-6)
        for j, (a, t, kw) in enumerate([
            (c, "Clean (Ocean)", dict(vmin=0, vmax=1)),
            (p, "Conv-DAE Recon", dict(vmin=0, vmax=1)),
            (err, "|Recon - Clean|", dict(cmap="magma", vmin=0, vmax=emax))]):
            im = axes[r, j].imshow(np.ma.masked_array(a, mask=land), **kw)
            axes[r, j].set_title(f"{t} #{i}"); axes[r, j].axis("off")
            if j == 2:
                fig.colorbar(im, ax=axes[r, j], fraction=0.046)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_residual_hist(clean, recon, mask, path):
    res = np.concatenate([(_as_2d_hw(recon[i]) - _as_2d_hw(clean[i]))[_as_2d_hw(mask[i]) > 0.5]
                          for i in range(len(clean))])
    s = {"mean": float(res.mean()), "std": float(res.std()), "median": float(np.median(res))}
    plt.figure(figsize=(7, 4.5))
    plt.hist(res, bins=100, color="#4C78A8", alpha=0.85)
    for k, ls in (("mean", "--"), ("median", ":")):
        plt.axvline(s[k], color="red", ls=ls, label=f"{k}={s[k]:.4f}")
    plt.title(f"Ocean residual (Recon - Clean), std={s['std']:.4f}")
    plt.xlabel("Residual"); plt.ylabel("Pixels"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return s


def plot_loss_curve(history_path, ckpt_epoch, path):
    hp = Path(history_path)
    if not hp.exists():
        return False
    h = json.loads(hp.read_text())
    tr, va = h.get("train_loss"), h.get("val_loss")
    if not tr or not va:
        return False
    ep = np.arange(1, len(tr) + 1)
    best = int(ckpt_epoch) if ckpt_epoch and ckpt_epoch > 0 else int(np.argmin(va)) + 1
    best = min(max(best, 1), len(va))
    plt.figure(figsize=(8, 4.5))
    plt.plot(ep, tr, label="Train"); plt.plot(ep, va, label="Val")
    plt.scatter([best], [va[best - 1]], c="red", zorder=3, label=f"Best epoch {best}")
    plt.yscale("log"); plt.xlabel("Epoch"); plt.ylabel("Masked MSE (log)")
    plt.title("Loss curve"); plt.legend(); plt.grid(alpha=0.3, which="both")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return True


def plot_uniform_grid(noisy, clean, gauss, recon, mask, path, n=4):
    n = min(n, len(clean))
    idx = np.linspace(0, len(clean) - 1, n).astype(int)
    errs = [np.abs(_as_2d_hw(recon[i]) - _as_2d_hw(clean[i]))[_as_2d_hw(mask[i]) > 0.5] for i in idx]
    emax = max(max((float(e.max()) for e in errs if e.size), default=0.0), 1e-6)
    cm = plt.get_cmap("viridis").copy(); cm.set_bad("lightgray")
    em = plt.get_cmap("magma").copy(); em.set_bad("lightgray")
    titles = ["Clean", "Noisy", "Gaussian", "Conv-DAE", "|Recon - Clean|"]
    fig, axes = plt.subplots(n, 5, figsize=(15, 3.1 * n), squeeze=False)
    for r, i in enumerate(idx):
        land = _as_2d_hw(mask[i]) < 0.5
        arrs = [clean[i], noisy[i], gauss[i], recon[i],
                np.abs(_as_2d_hw(recon[i]) - _as_2d_hw(clean[i]))]
        for j, a in enumerate(arrs):
            im = axes[r, j].imshow(np.ma.masked_array(_as_2d_hw(a), mask=land),
                                   cmap=em if j == 4 else cm,
                                   vmin=0, vmax=emax if j == 4 else 1)
            axes[r, j].axis("off")
            if r == 0:
                axes[r, j].set_title(titles[j])
        axes[r, 0].text(-0.05, 0.5, f"#{i}", transform=axes[r, 0].transAxes, ha="right", va="center")
        fig.colorbar(im, ax=axes[r, 4], fraction=0.046)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_psnr_vs_ocean(ratio, psnr, path):
    ok = np.isfinite(psnr)
    q1, med, q3 = np.percentile(psnr[ok], [25, 50, 75])
    plt.figure(figsize=(7, 4.5))
    plt.scatter(ratio[ok], psnr[ok], s=14, alpha=0.6)
    plt.axhline(med, color="red", label=f"median={med:.2f} dB")
    plt.axhspan(q1, q3, color="red", alpha=0.12, label=f"IQR=[{q1:.2f}, {q3:.2f}]")
    plt.xlabel("Ocean ratio"); plt.ylabel("Conv-DAE PSNR (dB)")
    plt.title("PSNR vs ocean ratio (test patches)"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return {"median": float(med), "q1": float(q1), "q3": float(q3)}


# ---------- summary ----------
def _f(v, nd=4):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v))


def write_summary(m, res, iqr, path):
    meta = m["meta"]
    rows = [
        "# Diagnostic Summary", "",
        "| Method | PSNR mean (dB) | Delta (Conv-DAE - method) |", "|---|---|---|",
        f"| Noisy | {_f(m.get('noisy_psnr_mean'), 2)} | {_f(m.get('psnr_gain_vs_noisy'), 2)} |",
        f"| Gaussian | {_f(m.get('gaussian_baseline_psnr_mean'), 2)} | {_f(m.get('psnr_gain_vs_gaussian'), 2)} |",
        f"| Conv-DAE | {_f(m.get('dae_recon_psnr_mean'), 2)} | - |", "",
        "| Item | Value |", "|---|---|",
        f"| ckpt_epoch | {_f(m.get('ckpt_epoch'))} |",
        f"| best_val_loss | {_f(m.get('best_val_loss'), 6)} |",
        f"| n_test_patches | {_f(m.get('n_test_patches'))} |",
        f"| min_val | {_f(meta.get('min_val'))} |",
        f"| max_val | {_f(meta.get('max_val'))} |",
        f"| ocean residual mean | {_f(res['mean'], 5)} |",
        f"| ocean residual std | {_f(res['std'], 5)} |",
        f"| ocean residual median | {_f(res['median'], 5)} |",
        f"| per-patch PSNR median [IQR] | {_f(iqr['median'], 2)} [{_f(iqr['q1'], 2)}, {_f(iqr['q3'], 2)}] |",
    ]
    Path(path).write_text("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-path", default="data/processed/sst_patches_64_sigma0.08.npz")
    ap.add_argument("--ckpt-path", default="outputs/checkpoints/best_dae.pt")
    ap.add_argument("--metrics-json", default="outputs/checkpoints/metrics_test.json")
    ap.add_argument("--history-json", default="outputs/checkpoints/history.json")
    ap.add_argument("--out-json-dir", default="outputs/checkpoints")
    ap.add_argument("--fig-dir", default="outputs/figures")
    ap.add_argument("--n-samples", type=int, default=4)
    a = ap.parse_args()

    fig_dir, out_dir = Path(a.fig_dir), Path(a.out_json_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m = load_metrics(a.metrics_json)
    deltas = plot_psnr_bar(m, fig_dir / "psnr_comparison_bar.png")
    plot_loss_curve(a.history_json, m.get("ckpt_epoch"), fig_dir / "loss_curve_log.png")

    noisy, clean, mask = load_test(a.npz_path)
    recon = reconstruct(load_model(a.ckpt_path, device), noisy, device)
    gauss = np.stack([gaussian_filter(_as_2d_hw(p), sigma=1.0) for p in noisy])

    plot_error_grid(clean, recon, mask, fig_dir / "error_grid_multisample.png", a.n_samples)
    plot_uniform_grid(noisy, clean, gauss, recon, mask, fig_dir / "error_grid_uniform.png", a.n_samples)
    res = plot_residual_hist(clean, recon, mask, fig_dir / "residual_histogram.png")

    psnr = np.array([_psnr(recon[i], clean[i], mask[i]) for i in range(len(clean))])
    ratio = np.array([float((_as_2d_hw(mask[i]) > 0.5).mean()) for i in range(len(clean))])
    iqr = plot_psnr_vs_ocean(ratio, psnr, fig_dir / "psnr_vs_ocean_ratio.png")

    write_summary(m, res, iqr, out_dir / "summary_table.md")
    print(json.dumps({"psnr_deltas": deltas, "residual": res, "patch_psnr": iqr}, indent=2))


if __name__ == "__main__":
    main()
