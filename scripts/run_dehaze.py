from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dcp import DCPParams, dehaze_dcp
from src.dataset_utils import list_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DCP dehazing on a folder.")
    parser.add_argument("--input", type=str, required=True, help="Input folder containing hazy images.")
    parser.add_argument("--output", type=str, required=True, help="Output folder for dehazed results.")
    parser.add_argument("--save-transmission", action="store_true", help="Save refined transmission maps.")
    parser.add_argument("--patch-size", type=int, default=15)
    parser.add_argument("--omega", type=float, default=0.95)
    parser.add_argument("--t0", type=float, default=0.1)
    parser.add_argument("--guide-radius", type=int, default=40)
    parser.add_argument("--guide-eps", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    params = DCPParams(
        patch_size=args.patch_size,
        omega=args.omega,
        t0=args.t0,
        guide_radius=args.guide_radius,
        guide_eps=args.guide_eps,
    )

    hazy_images = list_images(input_root)
    if not hazy_images:
        raise ValueError(f"No images found in {input_root}")

    t_root = output_root / "transmission"
    if args.save_transmission:
        t_root.mkdir(parents=True, exist_ok=True)

    for hazy_path in tqdm(hazy_images, desc="Dehazing"):
        image = cv2.imread(str(hazy_path))
        if image is None:
            continue
        dehazed, t_map, _ = dehaze_dcp(image, params)

        out_path = output_root / f"{hazy_path.stem}_dehazed{hazy_path.suffix}"
        cv2.imwrite(str(out_path), dehazed)

        if args.save_transmission:
            t_vis = (t_map * 255.0).astype("uint8")
            cv2.imwrite(str(t_root / f"{hazy_path.stem}_t.png"), t_vis)

    print(f"Saved results to: {output_root}")


if __name__ == "__main__":
    main()
