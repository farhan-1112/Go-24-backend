"""Component 5: Evidence Image Quality Assessment (weight 10%).

Checks blur (Laplacian variance), brightness (dark/overexposed), contrast, and resolution.
Provides clear, actionable retake guidance without discarding evidence silently.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.services.evidence_integrity.config import IntegrityConfig


def assess_image_quality(
    raw_bytes: bytes,
    *,
    config: Optional[IntegrityConfig] = None,
) -> Dict[str, Any]:
    cfg = config or IntegrityConfig()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            img = ImageOps.exif_transpose(im).convert("RGB")
            w, h = img.size
            if max(w, h) > 960:
                img.thumbnail((960, 960), Image.Resampling.BILINEAR)
            gray = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    except Exception:
        return {
            "status": "FAILED",
            "score": 0.0,
            "blur_score": 0.0,
            "brightness_score": 0.0,
            "contrast_score": 0.0,
            "resolution_valid": False,
            "width": 0,
            "height": 0,
            "quality_score": 0.0,
            "quality_classification": "unreadable",
            "quality_warnings": ["unreadable_image"],
            "retake_recommended": True,
            "explanation": "Image could not be decoded. Please capture and upload a clear JPEG, PNG, or WebP photograph.",
        }

    blur_val = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_val = float(np.mean(gray))
    contrast_val = float(np.std(gray))
    resolution_valid = min(w, h) >= cfg.min_short_edge_px

    warnings: List[str] = []
    messages: List[str] = []
    score = 100.0

    if not resolution_valid:
        warnings.append("low_resolution")
        messages.append(
            f"Image resolution ({w}×{h}) is small (minimum short side: {cfg.min_short_edge_px}px)."
        )
        score -= 35.0

    if blur_val < cfg.blur_severe_laplacian:
        warnings.append("severely_blurry")
        messages.append(
            "Your photograph appears too blurry to clearly identify the reported problem. "
            "Please capture another photograph from a closer distance with steady hands."
        )
        score -= 40.0
    elif blur_val < cfg.blur_warn_laplacian:
        warnings.append("moderately_blurry")
        messages.append("Image sharpness is somewhat low; a clearer photo may help officer review.")
        score -= 16.0

    if brightness_val < cfg.dark_brightness_mean:
        warnings.append("too_dark")
        messages.append("Image is very dark. Please retake in better lighting or daylight.")
        score -= 28.0
    elif brightness_val > cfg.overexposed_brightness_mean:
        warnings.append("overexposed")
        messages.append("Image appears overexposed/washed out. Please avoid direct glare and retake.")
        score -= 24.0

    if contrast_val < cfg.low_contrast_std:
        warnings.append("low_contrast")
        messages.append("Image has very low contrast, making details hard to distinguish.")
        score -= 15.0

    final = round(max(0.0, min(100.0, score)), 2)
    if final >= 80.0:
        cls, status = "good", "PASS"
    elif final >= 55.0:
        cls, status = "fair", "WARNING"
    else:
        cls, status = "poor", "WARNING"

    retake_recommended = bool(
        not resolution_valid
        or "severely_blurry" in warnings
        or "too_dark" in warnings
        or "overexposed" in warnings
    )
    explanation = " ".join(messages) if messages else "Image sharpness, lighting, contrast, and resolution are clear."

    return {
        "status": status,
        "score": final,
        "blur_score": round(blur_val, 2),
        "brightness_score": round(brightness_val, 2),
        "contrast_score": round(contrast_val, 2),
        "resolution_valid": resolution_valid,
        "width": w,
        "height": h,
        "quality_score": final,
        "quality_classification": cls,
        "quality_warnings": warnings,
        "retake_recommended": retake_recommended,
        "explanation": explanation,
    }
