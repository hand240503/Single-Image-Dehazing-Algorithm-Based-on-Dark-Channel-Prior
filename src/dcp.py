from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class DCPParams:
    patch_size: int = 15
    omega: float = 0.95
    t0: float = 0.1
    guide_radius: int = 40
    guide_eps: float = 1e-3


def _normalize_to_float(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.dtype == np.uint8:
        return image_bgr.astype(np.float32) / 255.0
    image = image_bgr.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return np.clip(image, 0.0, 1.0)


def dark_channel(image_bgr: np.ndarray, patch_size: int) -> np.ndarray:
    """Compute dark channel map of a BGR image in [0, 1]."""
    image_min = np.min(image_bgr, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    return cv2.erode(image_min, kernel)


def estimate_atmospheric_light(
    image_bgr: np.ndarray, dark: np.ndarray, top_percent: float = 0.001
) -> np.ndarray:
    """
    Estimate atmospheric light A by selecting brightest pixels in dark channel.
    Returns A with shape (3,) in BGR order.
    """
    h, w = dark.shape
    num_pixels = h * w
    k = max(1, int(num_pixels * top_percent))

    dark_flat = dark.reshape(-1)
    image_flat = image_bgr.reshape(-1, 3)

    indices = np.argpartition(dark_flat, -k)[-k:]
    top_pixels = image_flat[indices]
    return top_pixels[np.argmax(np.sum(top_pixels, axis=1))]


def estimate_transmission(
    image_bgr: np.ndarray, atmospheric_light: np.ndarray, patch_size: int, omega: float
) -> np.ndarray:
    """Estimate coarse transmission map from normalized image."""
    norm_image = image_bgr / (atmospheric_light.reshape(1, 1, 3) + 1e-8)
    dark_norm = dark_channel(norm_image, patch_size)
    t = 1.0 - omega * dark_norm
    return np.clip(t, 0.0, 1.0)


def guided_filter(guide_gray: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Fast guided filter for single channel source."""
    kernel = (radius * 2 + 1, radius * 2 + 1)

    mean_I = cv2.boxFilter(guide_gray, cv2.CV_32F, kernel)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, kernel)
    corr_I = cv2.boxFilter(guide_gray * guide_gray, cv2.CV_32F, kernel)
    corr_Ip = cv2.boxFilter(guide_gray * src, cv2.CV_32F, kernel)

    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, kernel)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, kernel)
    q = mean_a * guide_gray + mean_b
    return np.clip(q, 0.0, 1.0)


def recover_radiance(
    image_bgr: np.ndarray, transmission: np.ndarray, atmospheric_light: np.ndarray, t0: float
) -> np.ndarray:
    """Recover haze-free image using atmospheric scattering model inversion."""
    t = np.maximum(transmission, t0)
    t_3 = np.repeat(t[:, :, np.newaxis], 3, axis=2)
    radiance = (image_bgr - atmospheric_light.reshape(1, 1, 3)) / t_3 + atmospheric_light.reshape(1, 1, 3)
    return np.clip(radiance, 0.0, 1.0)


def dehaze_dcp(image_bgr: np.ndarray, params: DCPParams | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Full DCP dehazing pipeline.
    Returns:
      - dehazed image in uint8 BGR
      - refined transmission map in float32 [0, 1]
      - atmospheric light in float32 [0, 1]
    """
    if params is None:
        params = DCPParams()

    image = _normalize_to_float(image_bgr)
    dark = dark_channel(image, params.patch_size)
    atmospheric_light = estimate_atmospheric_light(image, dark)
    coarse_t = estimate_transmission(image, atmospheric_light, params.patch_size, params.omega)

    guide_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    refined_t = guided_filter(guide_gray, coarse_t, params.guide_radius, params.guide_eps)

    dehazed = recover_radiance(image, refined_t, atmospheric_light, params.t0)
    dehazed_uint8 = (dehazed * 255.0).astype(np.uint8)
    return dehazed_uint8, refined_t.astype(np.float32), atmospheric_light.astype(np.float32)
