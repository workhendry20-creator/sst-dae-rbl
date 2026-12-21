"""Copy core figures into assets/ (idempotent: unchanged files are skipped).

Usage: python scripts/sync_assets.py [--src-fig-dir DIR] [--dest-dir assets]
"""
import argparse
import filecmp
import shutil
import sys
from pathlib import Path

CORE_FIGURES = [
    "loss_curve.png",
    "loss_curve_log.png",
    "psnr_comparison_bar.png",
    "error_grid_uniform.png",
    "residual_histogram.png",
]
CANDIDATE_SRC = [
    "/content/drive/MyDrive/sst-dae-rbl/outputs/figures",
    "outputs/figures",
]


def default_src() -> str:
    for c in CANDIDATE_SRC:
        if Path(c).is_dir():
            return c
    return CANDIDATE_SRC[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-fig-dir", default=default_src())
    ap.add_argument("--dest-dir", default="assets")
    a = ap.parse_args()

    src, dest = Path(a.src_fig_dir), Path(a.dest_dir)
    if not src.is_dir():
        print(f"Source dir not found: {src}", file=sys.stderr)
        return 1
    dest.mkdir(parents=True, exist_ok=True)

    copied = skipped = missing = 0
    for name in CORE_FIGURES:
        s, d = src / name, dest / name
        if not s.exists():
            print(f"missing   {name}")
            missing += 1
        elif d.exists() and filecmp.cmp(s, d, shallow=False):
            print(f"unchanged {name}")
            skipped += 1
        else:
            shutil.copy2(s, d)
            print(f"copied    {name}")
            copied += 1
    print(f"Done: {copied} copied, {skipped} unchanged, {missing} missing (src={src}, dest={dest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
