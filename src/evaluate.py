import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
import torch

from src.dataset import load_sst_splits
from src.model import ConvDenoisingAutoencoder



def _prepare_eval_batch(batch, device: torch.device) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        x = batch.detach().float()
    else:
        x = torch.from_numpy(np.asarray(batch)).float()

    if x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 3:
        x = x.unsqueeze(1)
    elif x.ndim == 4:
        if x.shape[1] != 1 and x.shape[-1] == 1:
            x = x.permute(0, 3, 1, 2)
    elif x.ndim >= 5:
        while x.ndim > 4:
            if x.shape[1] == 1:
                x = x.squeeze(1)
            elif x.shape[-1] == 1:
                x = x.squeeze(-1)
            else:
                squeezed = False
                for ax in range(1, x.ndim):
                    if x.shape[ax] == 1:
                        x = x.squeeze(ax)
                        squeezed = True
                        break
                if not squeezed:
                    break
        if x.ndim == 4 and x.shape[1] != 1 and x.shape[-1] == 1:
            x = x.permute(0, 3, 1, 2)

    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"Expected input convertible to (B, 1, H, W), got shape {tuple(x.shape)}")

    return x.contiguous().to(device)


def _as_2d_hw(arr) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim > 2:
        a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) array after squeezing singletons, got shape {a.shape}")
    return a


def masked_psnr(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, data_range: float = 1.0) -> float:
    pred_2d = _as_2d_hw(pred)
    target_2d = _as_2d_hw(target)
    mask_2d = _as_2d_hw(mask)
    valid = mask_2d > 0.5
    if not np.any(valid):
        return float("nan")
    mse = float(np.mean((pred_2d[valid] - target_2d[valid]) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 20.0 * np.log10(data_range) - 10.0 * np.log10(mse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-path", default="data/processed/sst_patches_64_sigma0.08.npz")
    parser.add_argument("--ckpt-path", default="outputs/checkpoints/best_dae.pt")
    parser.add_argument("--out-json-dir", default="outputs/checkpoints")
    parser.add_argument("--fig-dir", default="outputs/figures")
    args = parser.parse_args()

    out_json_dir = Path(args.out_json_dir)
    fig_dir = Path(args.fig_dir)
    out_json_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, meta = load_sst_splits(args.npz_path)
    te_noisy, te_clean, te_mask = splits["test"]

    ckpt = torch.load(args.ckpt_path, map_location=device)
    model = ConvDenoisingAutoencoder(latent_dim=ckpt.get("latent_dim", 128)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    recons, latents = [], []
    batch_size = 128
    with torch.no_grad():
        for i in range(0, len(te_noisy), batch_size):
            x = _prepare_eval_batch(te_noisy[i:i + batch_size], device)
            recon, z = model(x)
            recons.append(recon[:, 0].cpu().numpy())
            latents.append(z.cpu().numpy())

    recon_all = np.concatenate(recons, axis=0)
    z_all = np.concatenate(latents, axis=0)
    gauss_all = np.array([gaussian_filter(_as_2d_hw(patch), sigma=1.0) for patch in te_noisy])

    noisy_psnrs = [masked_psnr(_as_2d_hw(te_noisy[i]), _as_2d_hw(te_clean[i]), _as_2d_hw(te_mask[i])) for i in range(len(te_clean))]
    gauss_psnrs = [masked_psnr(_as_2d_hw(gauss_all[i]), _as_2d_hw(te_clean[i]), _as_2d_hw(te_mask[i])) for i in range(len(te_clean))]
    recon_psnrs = [masked_psnr(_as_2d_hw(recon_all[i]), _as_2d_hw(te_clean[i]), _as_2d_hw(te_mask[i])) for i in range(len(te_clean))]

    metrics = {
        "n_test_patches": int(len(te_clean)),
        "ckpt_epoch": int(ckpt.get("epoch", -1)),
        "best_val_loss": float(ckpt.get("best_val_loss", -1.0)),
        "noisy_psnr_mean": float(np.mean(noisy_psnrs)),
        "gaussian_baseline_psnr_mean": float(np.mean(gauss_psnrs)),
        "dae_recon_psnr_mean": float(np.mean(recon_psnrs)),
        "psnr_gain_vs_noisy": float(np.mean(recon_psnrs) - np.mean(noisy_psnrs)),
        "psnr_gain_vs_gaussian": float(np.mean(recon_psnrs) - np.mean(gauss_psnrs)),
        "meta": meta,
    }
    with open(out_json_dir / "metrics_test.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    for i in range(3):
        m = _as_2d_hw(te_mask[i]) < 0.5
        panels = [
            (np.ma.masked_array(_as_2d_hw(te_noisy[i]), mask=m), f"Noisy #{i} (PSNR {noisy_psnrs[i]:.2f})"),
            (np.ma.masked_array(_as_2d_hw(recon_all[i]), mask=m), f"Recon #{i} (PSNR {recon_psnrs[i]:.2f})"),
            (np.ma.masked_array(_as_2d_hw(te_clean[i]), mask=m), f"Clean #{i}"),
        ]
        for j, (arr, title) in enumerate(panels):
            axes[i, j].imshow(arr, vmin=0.0, vmax=1.0)
            axes[i, j].set_title(title)
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "denoising_comparison.png", dpi=150)
    plt.close()

    pca = PCA(n_components=2)
    coords = pca.fit_transform(z_all)
    mean_sst = np.array([
        float(np.mean(_as_2d_hw(te_clean[i])[_as_2d_hw(te_mask[i]) > 0.5])) if np.any(_as_2d_hw(te_mask[i]) > 0.5) else 0.0
        for i in range(len(te_clean))
    ])

    plt.figure(figsize=(7, 5))
    sc = plt.scatter(coords[:, 0], coords[:, 1], c=mean_sst, cmap="coolwarm", s=16, alpha=0.85)
    plt.colorbar(sc, label="Mean Normalized Sea SST")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title("Latent Space (PCA) - Test Set")
    plt.tight_layout()
    plt.savefig(fig_dir / "latent_pca.png", dpi=150)
    plt.close()

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
