from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _to_rgb_float(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.dtype == np.uint8:
        img = image_bgr.astype(np.float32) / 255.0
    else:
        img = image_bgr.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0
    return cv2.cvtColor(np.clip(img, 0.0, 1.0), cv2.COLOR_BGR2RGB)


def compute_psnr_ssim(pred_bgr: np.ndarray, gt_bgr: np.ndarray) -> tuple[float, float]:
    pred = _to_rgb_float(pred_bgr)
    gt = _to_rgb_float(gt_bgr)
    psnr = peak_signal_noise_ratio(gt, pred, data_range=1.0)
    ssim = structural_similarity(gt, pred, data_range=1.0, channel_axis=2)
    return float(psnr), float(ssim)
