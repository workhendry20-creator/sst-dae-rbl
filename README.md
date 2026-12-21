# sst-dae-rbl

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/workhendry20-creator/sst-dae-rbl/blob/main/sst_dae_rbl.ipynb)

Convolutional Denoising Autoencoder (DAE) untuk mereduksi noise acak pada patch SST 64x64 dengan evaluasi berbasis binary mask laut-daratan.

## Ringkasan Model
- **Tugas:** denoising `noisy -> clean` pada patch SST 64x64 (1 kanal).
- **Arsitektur:** Conv-DAE dengan bottleneck latent 128-D.
- **Loss:** masked MSE (hanya piksel laut).
- **Metrik:** masked PSNR pada piksel laut, dibandingkan dengan baseline Noisy dan filter Gaussian.

## Hasil Utama
Hasil dihasilkan oleh `src/diagnostics.py` ke `outputs/checkpoints/summary_table.md` (tabel PSNR, delta, residual laut, epoch terbaik). Salin tabelnya ke sini setelah menjalankan evaluasi.

| Method | PSNR mean (dB) |
|---|---|
| Noisy | (lihat `summary_table.md`) |
| Gaussian | (lihat `summary_table.md`) |
| Conv-DAE | (lihat `summary_table.md`) |

Figur (muncul setelah `scripts/sync_assets.py` dijalankan):

![PSNR comparison](assets/psnr_comparison_bar.png)
![Error grid](assets/error_grid_uniform.png)
![Residual histogram](assets/residual_histogram.png)
![Loss curve](assets/loss_curve_log.png)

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
