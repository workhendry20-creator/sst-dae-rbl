# sst-dae-rbl

Convolutional Denoising Autoencoder (DAE) untuk mereduksi noise acak pada patch SST 64x64 dengan evaluasi berbasis binary mask laut-daratan.

## Catatan Data
- `data/raw/sst.mnmean.nc` berstatus filled (tanpa `NaN`), sehingga pemisahan laut-daratan pada pelatihan dan evaluasi mengandalkan mask (`tr_mask`, `va_mask`, `te_mask`) di `data/processed/sst_patches_64_sigma0.08.npz`.

## Menjalankan
- Training: `PYTHONPATH=. python src/train.py --epochs 50`
- Evaluasi: `PYTHONPATH=. python src/evaluate.py`
