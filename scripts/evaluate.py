from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import list_images, match_hazy_to_gt
from src.dcp import DCPParams, dehaze_dcp
from src.metrics import compute_psnr_ssim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DCP using PSNR/SSIM.")
    parser.add_argument("--hazy-dir", type=str, required=True, help="Directory with hazy images.")
    parser.add_argument("--gt-dir", type=str, required=True, help="Directory with GT clean images.")
    parser.add_argument("--out-csv", type=str, default="results/eval_results.csv")
    parser.add_argument("--save-images-dir", type=str, default="", help="Optional: save dehazed images.")
    parser.add_argument("--patch-size", type=int, default=15)
    parser.add_argument("--omega", type=float, default=0.95)
    parser.add_argument("--t0", type=float, default=0.1)
    parser.add_argument("--guide-radius", type=int, default=40)
    parser.add_argument("--guide-eps", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hazy_dir = Path(args.hazy_dir)
    gt_dir = Path(args.gt_dir)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    save_dir = Path(args.save_images_dir) if args.save_images_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    params = DCPParams(
        patch_size=args.patch_size,
        omega=args.omega,
        t0=args.t0,
        guide_radius=args.guide_radius,
        guide_eps=args.guide_eps,
    )

    hazy_images = list_images(hazy_dir)
    pairs = match_hazy_to_gt(hazy_images, gt_dir)
    if not pairs:
        raise ValueError("No matching hazy/GT pairs were found. Check filename mapping.")

    rows: list[dict[str, str | float]] = []
    psnr_values: list[float] = []
    ssim_values: list[float] = []

    for hazy_path, gt_path in tqdm(pairs, desc="Evaluating"):
        hazy = cv2.imread(str(hazy_path))
        gt = cv2.imread(str(gt_path))
        if hazy is None or gt is None:
            continue

        dehazed, _, _ = dehaze_dcp(hazy, params)
        if dehazed.shape[:2] != gt.shape[:2]:
            dehazed = cv2.resize(dehazed, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)

        psnr, ssim = compute_psnr_ssim(dehazed, gt)
        psnr_values.append(psnr)
        ssim_values.append(ssim)

        if save_dir is not None:
            cv2.imwrite(str(save_dir / f"{hazy_path.stem}_dehazed.png"), dehazed)

        rows.append(
            {
                "hazy_image": str(hazy_path),
                "gt_image": str(gt_path),
                "psnr": psnr,
                "ssim": ssim,
            }
        )

    mean_psnr = float(np.mean(psnr_values))
    mean_ssim = float(np.mean(ssim_values))

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["hazy_image", "gt_image", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"hazy_image": "MEAN", "gt_image": "-", "psnr": mean_psnr, "ssim": mean_ssim})

    print(f"Pairs evaluated: {len(rows)}")
    print(f"Mean PSNR: {mean_psnr:.4f}")
    print(f"Mean SSIM: {mean_ssim:.4f}")
    print(f"Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()
