from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import list_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check dataset structure and image counts.")
    parser.add_argument("--root", type=str, default=".", help="Project root or dataset root.")
    return parser.parse_args()


def count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return len(list_images(folder))


def main() -> None:
    args = parse_args()
    root = Path(args.root)

    candidates = {
        "indoor_hazy": root / "indoor" / "hazy",
        "indoor_gt": root / "indoor" / "gt",
        "outdoor_hazy": root / "outdoor" / "hazy",
        "outdoor_gt": root / "outdoor" / "gt",
        "reside": root / "datasets" / "RESIDE",
        "haze4k": root / "datasets" / "Haze4K",
    }

    print("Dataset check:")
    for key, path in candidates.items():
        print(f"- {key}: {count_images(path)} images ({path})")


if __name__ == "__main__":
    main()
