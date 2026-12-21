# sst-dae-rbl

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/workhendry20-creator/sst-dae-rbl/blob/main/sst_dae_rbl.ipynb)

Convolutional Denoising Autoencoder (DAE) untuk mereduksi noise acak pada patch SST 64x64 dengan evaluasi berbasis binary mask laut-daratan.

## Ringkasan Model
- **Tugas:** denoising `noisy -> clean` pada patch SST 64x64 (1 kanal).
- **Arsitektur:** Conv-DAE dengan bottleneck latent 128-D.
- **Loss:** masked MSE (hanya piksel laut).
- **Metrik:** masked PSNR pada piksel laut, dibandingkan dengan baseline Noisy dan filter Gaussian.

## Hasil Utama
Run `run_50ep` (50 epoch, 342 patch test, best val loss `0.000348`, rentang SST `[26.20, 30.80]`). Ringkasan lengkap ada di `outputs/<RUN_TAG>/summary_table.md`.

| Model / Metrik | Masked PSNR (dB) | Δ vs Noisy (dB) | Δ vs Gaussian (dB) |
|---|---:|---:|---:|
| Noisy Input | 21.96 | 0.00 | - |
| Gaussian Baseline | 31.01 | +9.05 | 0.00 |
| **Conv-DAE (ep 50)** | **36.67** | **+14.71** | **+5.66** |

Residual laut (`Recon - Clean`): mean `-0.0001`, median `-0.0002`, std `0.0160`.

### Langkah 6: Evaluasi Test Set
Kurva loss training:

![Loss curve](assets/loss_curve.png)

Perbandingan Noisy | Recon | Clean:

![Denoising comparison](assets/denoising_comparison.png)

Ruang laten (PCA 2D):

![Latent PCA](assets/latent_pca.png)

### Langkah 7A-7B: Metrik & Konvergensi
Kurva loss (skala log, penanda epoch terbaik) dan perbandingan masked PSNR:

![Loss curve log](assets/loss_curve_log.png)
![PSNR comparison](assets/psnr_comparison_bar.png)

### Langkah 7C: Diagnostik Spasial
Clean | Noisy | Gaussian | Conv-DAE | |Recon - Clean| dengan skala seragam:

![Error grid](assets/error_grid_uniform.png)

### Langkah 7D: Residu & Konsistensi Antar-Patch
![Residual histogram](assets/residual_histogram.png)
![PSNR vs ocean ratio](assets/psnr_vs_ocean_ratio.png)

## Catatan Data
- `data/raw/sst.mnmean.nc` berstatus filled (tanpa `NaN`), sehingga pemisahan laut-daratan pada pelatihan dan evaluasi mengandalkan mask (`tr_mask`, `va_mask`, `te_mask`) di `data/processed/sst_patches_64_sigma0.08.npz`.
- Data `.nc`/`.npz`, checkpoint `.pt`, dan arsip ZIP tidak ikut di Git (lihat `.gitignore`).

## Menjalankan
- Training: `PYTHONPATH=. python src/train.py --epochs 50`
- Evaluasi: `PYTHONPATH=. python src/evaluate.py`
- Diagnostik: `PYTHONPATH=. python src/diagnostics.py`

## Sync Aset (Opsional)
Sinkronisasi figur ke `assets/` bersifat opsional dan tidak diperlukan untuk training maupun evaluasi. Skrip hanya menyalin 5 figur inti ringan secara idempoten (file yang tidak berubah dilewati):

```
python scripts/sync_assets.py --src-fig-dir outputs/figures
```

Tanpa `--src-fig-dir`, skrip memakai folder figures Drive (`/content/drive/MyDrive/sst-dae-rbl/outputs/figures`) jika ada, jika tidak `outputs/figures`.
