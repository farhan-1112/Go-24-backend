"""OpenCV image preprocessing, 821-dim feature extraction, and visual quality metrics."""

from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np


def _get_hog_descriptor():
    hog_cls = getattr(cv2, "HOGDescriptor", None)
    if hog_cls is None:
        return None
    return hog_cls(
        _winSize=(128, 128),
        _blockSize=(32, 32),
        _blockStride=(32, 32),
        _cellSize=(16, 16),
        _nbins=9,
    )


def _compute_hog_576(gray128: np.ndarray) -> np.ndarray:
    """Compute 576-dim HOG (128x128, 32x32 block, 32x32 stride, 16x16 cell, 9 unsigned bins)."""
    hog = _get_hog_descriptor()
    if hog is not None:
        return hog.compute(gray128).flatten().astype(np.float32)

    img = gray128.astype(np.float32)
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[0, :] = img[1, :] - img[0, :]
    gy[-1, :] = img[-1, :] - img[-2, :]

    mag = np.sqrt(gx * gx + gy * gy)
    angle = (np.degrees(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    nbins = 9
    bin_width = 180.0 / nbins
    bin_idx = np.floor(angle / bin_width).astype(np.int32) % nbins

    # 8x8 cells of 16x16 pixels
    cells = np.zeros((8, 8, nbins), dtype=np.float32)
    for cy in range(8):
        y0, y1 = cy * 16, (cy + 1) * 16
        for cx in range(8):
            x0, x1 = cx * 16, (cx + 1) * 16
            b = bin_idx[y0:y1, x0:x1].ravel()
            m = mag[y0:y1, x0:x1].ravel()
            cells[cy, cx] = np.bincount(b, weights=m, minlength=nbins)

    # 4x4 non-overlapping blocks of 2x2 cells -> 4 * 4 * 4 * 9 = 576 dims
    blocks = []
    eps = 1e-6
    for by in range(0, 8, 2):
        for bx in range(0, 8, 2):
            block = cells[by : by + 2, bx : bx + 2].ravel()
            norm = np.sqrt(np.sum(block * block) + eps * eps)
            block = np.minimum(block / norm, 0.2)
            norm2 = np.sqrt(np.sum(block * block) + eps * eps)
            blocks.append(block / norm2)
    return np.concatenate(blocks).astype(np.float32)


def _hsv_hist(hsv: np.ndarray, h_bins: int = 12, s_bins: int = 8, v_bins: int = 8) -> np.ndarray:
    h_hist = cv2.calcHist([hsv], [0], None, [h_bins], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [s_bins], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [v_bins], [0, 256]).flatten()
    vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    total = vec.sum()
    return vec / total if total > 0 else vec


def _grid_stats(arr: np.ndarray, grid: int = 3) -> np.ndarray:
    h, w = arr.shape[:2]
    ch, cw = h // grid, w // grid
    feats = []
    for r in range(grid):
        for c in range(grid):
            patch = arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            feats.append(patch.mean(axis=(0, 1)))
            feats.append(patch.std(axis=(0, 1)))
    return np.concatenate(feats).astype(np.float32)


def compute_visual_content_stats(bgr_image: np.ndarray) -> Dict[str, float]:
    """Compute basic texture and edge statistics to detect blank or obstructed frames."""
    img160 = cv2.resize(bgr_image, (160, 160), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img160, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    return {
        "intensity_std": float(gray.std()),
        "laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "edge_density": float(np.mean(edges > 0)),
    }


def compute_visual_quality(bgr_image: np.ndarray) -> Dict[str, Any]:
    """Compute non-blocking sharpness and exposure telemetry for an image frame."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())
    return {
        "blur_score": round(blur_score, 2),
        "mean_brightness": round(mean_brightness, 2),
        "is_blurry": blur_score < 35.0,
        "is_underexposed": mean_brightness < 25.0,
        "is_overexposed": mean_brightness > 235.0,
    }


def extract_features(bgr_image: np.ndarray) -> np.ndarray:
    """Extract a fixed 821-dimensional feature vector from a BGR OpenCV image."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Empty image passed to extract_features")

    img160 = cv2.resize(bgr_image, (160, 160), interpolation=cv2.INTER_AREA)
    img128 = cv2.resize(bgr_image, (128, 128), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(img160, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img160, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    gray160 = cv2.cvtColor(img160, cv2.COLOR_BGR2GRAY)
    gray128 = cv2.cvtColor(img128, cv2.COLOR_BGR2GRAY)

    # 1. Global + 2x2 spatial pyramid HSV histograms (5 * 28 = 140 dims)
    hsv_feats = [_hsv_hist(hsv)]
    half = 80
    for r in range(2):
        for c in range(2):
            hsv_feats.append(_hsv_hist(hsv[r * half : (r + 1) * half, c * half : (c + 1) * half]))

    # 2. Lab global (6 dims) + 3x3 spatial color moments (54 dims)
    lab_global = np.concatenate([lab.mean(axis=(0, 1)), lab.std(axis=(0, 1))]).astype(np.float32)
    lab_grid = _grid_stats(lab, grid=3)

    # 3. Center vs border luminance & darkness ratio (helps open manhole / pothole)
    center = gray160[40:120, 40:120].astype(np.float32) / 255.0
    border_mask = np.ones((160, 160), dtype=bool)
    border_mask[40:120, 40:120] = False
    border = gray160[border_mask].astype(np.float32) / 255.0
    dark_center_ratio = float(np.mean(center < 0.25))
    dark_global_ratio = float(np.mean((gray160.astype(np.float32) / 255.0) < 0.25))
    center_border_diff = float(border.mean() - center.mean())
    center_std = float(center.std())

    # 4. Edge, gradient, and texture features (27 + 15 dims)
    gx = cv2.Sobel(gray160, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray160, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    lap = cv2.Laplacian(gray160, cv2.CV_32F)
    edges = cv2.Canny(gray160, 60, 160)

    edge_grid = []
    step = 160 // 3
    for r in range(3):
        for c in range(3):
            ep = edges[r * step : (r + 1) * step, c * step : (c + 1) * step]
            mp = mag[r * step : (r + 1) * step, c * step : (c + 1) * step]
            edge_grid.extend([float(np.mean(ep > 0)), float(mp.mean() / 255.0), float(mp.std() / 255.0)])

    gx_mean = float(np.mean(np.abs(gx)) / 255.0)
    gy_mean = float(np.mean(np.abs(gy)) / 255.0)
    hv_ratio = gx_mean / (gy_mean + 1e-5)

    blur = cv2.GaussianBlur(gray160.astype(np.float32), (9, 9), 0)
    local_texture = np.abs(gray160.astype(np.float32) - blur) / 255.0
    texture_stats = np.array(
        [
            float(np.mean(edges > 0)),
            float(mag.mean() / 255.0),
            float(mag.std() / 255.0),
            float(np.percentile(mag, 90) / 255.0),
            float(lap.var() / 10000.0),
            float(local_texture.mean()),
            float(local_texture.std()),
            float(np.mean(local_texture < 0.03)),
            gx_mean,
            gy_mean,
            hv_ratio,
            dark_center_ratio,
            dark_global_ratio,
            center_border_diff,
            center_std,
        ],
        dtype=np.float32,
    )

    # 5. Saturation / colorfulness stats (3 dims)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    high_sat_ratio = float(np.mean(sat > 0.4))
    colorfulness_stats = np.array([float(sat.mean()), float(sat.std()), high_sat_ratio], dtype=np.float32)

    # 6. HOG descriptor on 128x128 grayscale (576 dims)
    hog_vec = _compute_hog_576(gray128)

    return np.concatenate(
        hsv_feats
        + [
            lab_global,
            lab_grid,
            np.array(edge_grid, dtype=np.float32),
            texture_stats,
            colorfulness_stats,
            hog_vec,
        ]
    ).astype(np.float32)
