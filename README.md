
# sst-dae-rbl

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/workhendry20-creator/sst-dae-rbl/blob/main/sst_dae_rbl.ipynb)

Pipeline **Convolutional Denoising Autoencoder (Conv-DAE)** untuk mereduksi noise pada patch Sea Surface Temperature (SST) berukuran `64×64` (`noisy -> clean`) dengan evaluasi berbasis mask laut-daratan.

## Ringkasan Teknis

- **Input / Target:** patch SST 1-kanal `64×64` (`tr_clean`, `tr_noisy`, `tr_mask` dan split `va_*`, `te_*` pada `sst_patches_64_sigma0.08.npz`).
- **Arsitektur:** Conv-DAE dengan *bottleneck* laten 128-D.
- **Loss & Metrik:** *masked MSE* saat training; *masked PSNR* pada piksel laut saat evaluasi agar piksel daratan/non-laut tidak mendistorsi gradien maupun skor.
- **Penyimpanan:** mendukung Google Drive (`MyDrive/sst-dae-rbl/outputs/<RUN_TAG>`) dengan *fallback* lokal.

## Hasil Evaluasi (Run 50 Epoch, `sigma=0.08`)

Evaluasi pada test set (342 patch, `ocean_ratio` ~`0.90`, rentang meta SST `26.20`–`30.80`):

| Model | Masked PSNR (dB) | Δ vs Noisy | Δ vs Gaussian |
|---|---:|---:|---:|
| Noisy Input | 21.96 | 0.00 | - |
| Gaussian Baseline | 31.01 | +9.05 | 0.00 |
| **Conv-DAE (50 ep)** | **36.67** | **+14.71** | **+5.66** |

- Best `val_loss`: `0.000348` (epoch 50).

## Struktur Repositori

```text
sst-dae-rbl/
├── assets/                 # Figur ringan hasil ekspor (opsional, untuk README)
├── data/
│   ├── processed/          # Dataset .npz (diabaikan Git)
│   └── raw/                # Data mentah .nc (diabaikan Git)
├── notebooks/              # Notebook eksplorasi (mis. 01_eda_sst.ipynb)
├── scripts/
│   └── sync_assets.py      # Sinkronisasi figur inti ke assets/
├── src/
│   ├── dataset.py          # Loader & mask handling
│   ├── model.py            # Definisi Conv-DAE
│   ├── train.py            # Training loop & checkpointing
│   ├── evaluate.py         # Evaluasi masked PSNR -> metrics_test.json
│   └── diagnostics.py      # Grafik lanjutan & summary_table.md
├── sst_dae_rbl.ipynb       # Workflow utama Colab (Langkah 1-6 + Bagian 7A-7D)
└── requirements.txt

```

## Panduan Menjalankan

### 1. Setup Lingkungan

```bash
git clone https://github.com/workhendry20-creator/sst-dae-rbl.git
cd sst-dae-rbl
pip install -r requirements.txt

```

### 2. Training, Evaluasi, dan Diagnostik

```bash
PYTHONPATH=. python src/train.py \
  --npz-path data/processed/sst_patches_64_sigma0.08.npz \
  --ckpt-dir outputs/run_50ep/checkpoints \
  --fig-dir outputs/run_50ep/figures \
  --epochs 50 --batch-size 128 --lr 1e-3 --latent-dim 128 --seed 42

PYTHONPATH=. python src/evaluate.py \
  --npz-path data/processed/sst_patches_64_sigma0.08.npz \
  --ckpt-path outputs/run_50ep/checkpoints/best_dae.pt \
  --out-json-dir outputs/run_50ep/checkpoints \
  --fig-dir outputs/run_50ep/figures

PYTHONPATH=. python src/diagnostics.py \
  --npz-path data/processed/sst_patches_64_sigma0.08.npz \
  --ckpt-path outputs/run_50ep/checkpoints/best_dae.pt

```

### 3. Alur Colab & Sinkronisasi Visualisasi

1. Buka `sst_dae_rbl.ipynb` di Colab (GPU T4) dan jalankan Langkah 1–6 (Drive mount + resolusi `RUN_TAG`, `CKPT_DIR`, `FIG_DIR`).
2. Jalankan Bagian **7A–7D** untuk menghasilkan `metrics_test.json`, `summary_table.md`, figur diagnostik, dan arsip ZIP ringan.
3. Salin figur inti ke `assets/` (hanya file PNG yang valid, tanpa `.npz`/`.nc`/`.pt`/ZIP):
```bash
python scripts/sync_assets.py --src-fig-dir outputs/run_50ep/figures
```

## Visualisasi

### Kurva loss training
![Kurva loss training](assets/loss_curve.png)

### Noisy | Recon | Clean
![Noisy | Recon | Clean](assets/denoising_comparison.png)

### Perbandingan masked PSNR
![Perbandingan masked PSNR](assets/psnr_comparison_bar.png)

### Grid error (skala seragam)
![Grid error (skala seragam)](assets/error_grid_uniform.png)

### Histogram residu laut
![Histogram residu laut](assets/residual_histogram.png)

### Ruang laten (PCA)
![Ruang laten (PCA)](assets/latent_pca.png)

## Catatan Data & Git

* File berat (`.nc`, `.npz`, `.pt`, arsip ZIP, dan isi mentah `outputs/`) dikecualikan lewat `.gitignore`.
* Jika `data/raw/sst.mnmean.nc` sudah terisi tanpa `NaN`, pemisahan laut-daratan tetap mengacu pada mask split (`tr_mask`, `va_mask`, `te_mask`) di berkas `.npz`.
