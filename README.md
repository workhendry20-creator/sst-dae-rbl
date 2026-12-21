# sst-dae-rbl

Convolutional Denoising Autoencoder (DAE) untuk mereduksi noise acak pada patch SST 64x64 dengan evaluasi berbasis binary mask laut-daratan.

## Catatan Data
- `data/raw/sst.mnmean.nc` berstatus filled (tanpa `NaN`), sehingga pemisahan laut-daratan pada pelatihan dan evaluasi mengandalkan mask (`tr_mask`, `va_mask`, `te_mask`) di `data/processed/sst_patches_64_sigma0.08.npz`.

## Menjalankan
- Training: `PYTHONPATH=. python src/train.py --epochs 50`
- Evaluasi: `PYTHONPATH=. python src/evaluate.py`
- Diagnostik: `PYTHONPATH=. python src/diagnostics.py`

## Sync Aset (Opsional)
Sinkronisasi figur ke `assets/` bersifat opsional dan tidak diperlukan untuk training maupun evaluasi. Skrip ini menyalin figur inti secara idempoten (file yang tidak berubah dilewati):

```
python scripts/sync_assets.py --src-fig-dir outputs/figures
```

Tanpa `--src-fig-dir`, skrip memakai folder figures Drive (`/content/drive/MyDrive/sst-dae-rbl/outputs/figures`) jika ada, jika tidak `outputs/figures`.
