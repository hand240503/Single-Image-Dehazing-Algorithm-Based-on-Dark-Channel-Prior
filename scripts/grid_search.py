from __future__ import annotations

import argparse
import csv
import itertools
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


def parse_csv_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grid search DCP parameters with PSNR/SSIM.")
    parser.add_argument("--hazy-dir", type=str, required=True)
    parser.add_argument("--gt-dir", type=str, required=True)
    parser.add_argument("--out-csv", type=str, default="results/grid_search.csv")
    parser.add_argument("--patch-sizes", type=str, default="15,31")
    parser.add_argument("--omegas", type=str, default="0.9,0.95,0.98")
    parser.add_argument("--t0s", type=str, default="0.08,0.1,0.15")
    parser.add_argument("--guide-radii", type=str, default="20,40,60")
    parser.add_argument("--guide-epsilons", type=str, default="0.0005,0.001,0.005")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hazy_dir = Path(args.hazy_dir)
    gt_dir = Path(args.gt_dir)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    hazy_images = list_images(hazy_dir)
    pairs = match_hazy_to_gt(hazy_images, gt_dir)
    if not pairs:
        raise ValueError("No matching hazy/GT pairs found.")

    patch_sizes = parse_csv_ints(args.patch_sizes)
    omegas = parse_csv_floats(args.omegas)
    t0s = parse_csv_floats(args.t0s)
    guide_radii = parse_csv_ints(args.guide_radii)
    guide_eps = parse_csv_floats(args.guide_epsilons)

    all_configs = list(itertools.product(patch_sizes, omegas, t0s, guide_radii, guide_eps))
    results: list[dict[str, float | int]] = []

    for patch, omega, t0, radius, eps in tqdm(all_configs, desc="Grid search"):
        params = DCPParams(patch_size=patch, omega=omega, t0=t0, guide_radius=radius, guide_eps=eps)
        psnr_values: list[float] = []
        ssim_values: list[float] = []

        for hazy_path, gt_path in pairs:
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

        if psnr_values and ssim_values:
            results.append(
                {
                    "patch_size": patch,
                    "omega": omega,
                    "t0": t0,
                    "guide_radius": radius,
                    "guide_eps": eps,
                    "mean_psnr": float(np.mean(psnr_values)),
                    "mean_ssim": float(np.mean(ssim_values)),
                }
            )

    results.sort(key=lambda r: (r["mean_ssim"], r["mean_psnr"]), reverse=True)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patch_size",
                "omega",
                "t0",
                "guide_radius",
                "guide_eps",
                "mean_psnr",
                "mean_ssim",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved grid-search results to: {out_csv}")
    if results:
        print("Best config:")
        print(results[0])


if __name__ == "__main__":
    main()
