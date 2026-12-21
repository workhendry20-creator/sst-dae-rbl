# sst-dae-rbl

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/workhendry20-creator/sst-dae-rbl/blob/main/sst_dae_rbl.ipynb)

Convolutional Denoising Autoencoder (DAE) untuk mereduksi noise acak pada patch SST 64x64 dengan evaluasi berbasis binary mask laut-daratan.

## Ringkasan Model
- **Tugas:** denoising `noisy -> clean` pada patch SST 64x64 (1 kanal).
- **Arsitektur:** Conv-DAE dengan bottleneck latent 128-D.
- **Loss:** masked MSE (hanya piksel laut).
- **Metrik:** masked PSNR pada piksel laut, dibandingkan dengan baseline Noisy dan filter Gaussian.

## Hasil Utama
Angka lengkap (PSNR, delta, residual laut, epoch terbaik) ada di `outputs/<RUN_TAG>/summary_table.md`, dihasilkan oleh `src/diagnostics.py` setelah evaluasi. Angka belum dicantumkan di sini karena belum ada hasil run yang di-commit.

**Figur:** belum ada PNG di `assets/`, jadi gambar sengaja tidak ditampilkan agar tidak broken. Untuk mengisinya, jalankan training, evaluasi, dan diagnostik, lalu:

```
python scripts/sync_assets.py --src-fig-dir outputs/<RUN_TAG>/figures
```

Commit PNG di `assets/`, lalu tambahkan di sini, misalnya `![PSNR comparison](assets/psnr_comparison_bar.png)`.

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
