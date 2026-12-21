import argparse
import json
import random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import load_sst_splits, masked_mse
from src.model import ConvDenoisingAutoencoder


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-path", default="data/processed/sst_patches_64_sigma0.08.npz")
    parser.add_argument("--ckpt-dir", default="outputs/checkpoints")
    parser.add_argument("--fig-dir", default="outputs/figures")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    ckpt_dir = Path(args.ckpt_dir)
    fig_dir = Path(args.fig_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, meta = load_sst_splits(args.npz_path)

    train_loader = DataLoader(splits["train"], batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(splits["val"], batch_size=args.batch_size, shuffle=False)

    model = ConvDenoisingAutoencoder(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_losses = []
        for noisy, clean, mask in train_loader:
            noisy, clean, mask = noisy.to(device), clean.to(device), mask.to(device)
            optimizer.zero_grad()
            recon, _ = model(noisy)
            loss = masked_mse(recon, clean, mask)
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())

        model.eval()
        va_losses = []
        with torch.no_grad():
            for noisy, clean, mask in val_loader:
                noisy, clean, mask = noisy.to(device), clean.to(device), mask.to(device)
                recon, _ = model(noisy)
                va_losses.append(masked_mse(recon, clean, mask).item())

        scheduler.step()
        tr_mean = float(np.mean(tr_losses))
        va_mean = float(np.mean(va_losses))
        history["train_loss"].append(tr_mean)
        history["val_loss"].append(va_mean)

        if va_mean < best_val:
            best_val = va_mean
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "latent_dim": args.latent_dim,
                    "best_val_loss": best_val,
                    "epoch": epoch,
                    "meta": meta,
                },
                ckpt_dir / "best_dae.pt",
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs:03d} | train={tr_mean:.6f} | val={va_mean:.6f} | best={best_val:.6f}")

    with open(ckpt_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    plt.figure(figsize=(8, 4))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Masked MSE")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "loss_curve.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
