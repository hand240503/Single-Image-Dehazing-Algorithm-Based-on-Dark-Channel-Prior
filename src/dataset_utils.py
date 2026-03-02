from __future__ import annotations

from pathlib import Path


VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[Path]:
    files = [p for p in folder.rglob("*") if p.suffix.lower() in VALID_EXTS]
    files.sort()
    return files


def match_hazy_to_gt(hazy_paths: list[Path], gt_root: Path) -> list[tuple[Path, Path]]:
    """
    Match hazy/clean pairs by stem. If direct stem match fails, try basename before '_'.
    """
    gt_images = list_images(gt_root)
    gt_map = {p.stem: p for p in gt_images}

    pairs: list[tuple[Path, Path]] = []
    for h in hazy_paths:
        stem = h.stem
        candidate = gt_map.get(stem)
        if candidate is None and "_" in stem:
            candidate = gt_map.get(stem.split("_")[0])
        if candidate is not None:
            pairs.append((h, candidate))
    return pairs
