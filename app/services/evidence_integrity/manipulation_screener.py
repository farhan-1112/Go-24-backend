"""Component 4: OpenCV Image Manipulation Screening (weight 20%).

Explainable forensic indicators ONLY:
  1. Error Level Analysis (ELA) variance & block-ratio anomaly
  2. Local noise variance inconsistency across grid tiles
  3. ORB keypoint matching for potential copy-move / repeated regions

IMPORTANT: ELA, recompression artifacts, and keypoint matches NEVER prove manipulation
or AI generation conclusively. This module returns explainable screening flags only
and NEVER auto-rejects an image on its own.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from app.services.evidence_integrity.config import IntegrityConfig


def screen_manipulation(
    raw_bytes: bytes,
    *,
    mime: str = "image/jpeg",
    config: Optional[IntegrityConfig] = None,
) -> Dict[str, Any]:
    cfg = config or IntegrityConfig()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            rgb = im.convert("RGB")
            # Cap working resolution so forensic checks remain fast & bounded
            if max(rgb.size) > 960:
                rgb.thumbnail((960, 960), Image.Resampling.BILINEAR)
            orig_arr = np.asarray(rgb, dtype=np.float32)

            # 1. Error Level Analysis (re-save at JPEG q=90 and compare residual distribution)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=90)
            buf.seek(0)
            with Image.open(buf) as resaved:
                resaved_arr = np.asarray(resaved.convert("RGB"), dtype=np.float32)
    except Exception:
        return {
            "status": "NOT AVAILABLE",
            "score": None,
            "manipulation_screening_completed": False,
            "suspicious_editing_indicators": [],
            "copy_move_suspicion": False,
            "compression_anomaly": False,
            "ela_mean": None,
            "ela_block_ratio": None,
            "noise_ratio": None,
            "copy_move_matches": 0,
            "forensic_risk_level": "unknown",
            "screening_explanation": "Image could not be decoded for manipulation screening.",
        }

    indicators: List[str] = []
    notes: List[str] = []

    diff = np.abs(orig_arr - resaved_arr)
    ela_map = np.mean(diff, axis=2)
    ela_mean = float(np.mean(ela_map))

    h, w = ela_map.shape
    tile_h, tile_w = max(16, h // 6), max(16, w // 6)
    tile_means = [
        float(np.mean(ela_map[y : y + tile_h, x : x + tile_w]))
        for y in range(0, max(1, h - tile_h + 1), tile_h)
        for x in range(0, max(1, w - tile_w + 1), tile_w)
    ]
    med_ela = max(0.35, float(np.median(tile_means)) if tile_means else 0.35)
    max_ela = float(np.max(tile_means)) if tile_means else 0.0
    ela_block_ratio = max_ela / med_ela

    compression_anomaly = False
    if (ela_block_ratio >= cfg.ela_block_ratio_warn and max_ela >= 6.0) or ela_mean >= cfg.ela_mean_high:
        compression_anomaly = True
        indicators.append("ela_compression_inconsistency")
        notes.append(
            f"Uneven JPEG compression residuals detected (mean={ela_mean:.1f}, block_ratio={ela_block_ratio:.2f}). "
            "Note: messaging recompression or sharp edges can also cause this."
        )

    # 2. Local noise variance inconsistency (Laplacian residual across grid tiles)
    gray = cv2.cvtColor(orig_arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    tile_stds = [
        float(np.std(lap[y : y + tile_h, x : x + tile_w]))
        for y in range(0, max(1, h - tile_h + 1), tile_h)
        for x in range(0, max(1, w - tile_w + 1), tile_w)
    ]
    med_noise = max(1.0, float(np.median(tile_stds)) if tile_stds else 1.0)
    max_noise = float(np.max(tile_stds)) if tile_stds else 0.0
    noise_ratio = max_noise / med_noise
    if noise_ratio >= cfg.noise_ratio_warn and max_noise >= 18.0:
        indicators.append("local_noise_inconsistency")
        notes.append(
            f"Local sharpness/noise differs sharply between regions (ratio={noise_ratio:.2f}; "
            "can reflect focus depth, sky/wall mix, or splicing)."
        )

    # 3. Lightweight ORB keypoint copy-move / repeated-region screening
    copy_move_matches = 0
    copy_move_suspicion = False
    try:
        orb = cv2.ORB_create(nfeatures=500)
        kps, desc = orb.detectAndCompute(gray, None)
        if desc is not None and len(kps) >= 30:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(desc, desc, k=3)
            min_spatial_dist = max(28.0, 0.08 * min(h, w))
            for group in matches:
                if len(group) < 2:
                    continue
                q_idx = group[0].queryIdx
                for m in group[1:]:
                    if m.trainIdx == q_idx:
                        continue
                    if m.distance <= 22:
                        p1 = kps[q_idx].pt
                        p2 = kps[m.trainIdx].pt
                        dist = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
                        if dist >= min_spatial_dist:
                            copy_move_matches += 1
                            break
            if copy_move_matches >= cfg.copy_move_min_matches:
                copy_move_suspicion = True
                indicators.append("copy_move_repeated_regions")
                notes.append(
                    f"Detected {copy_move_matches} distant similar keypoint pairs (may indicate cloned regions "
                    "or naturally repetitive textures like bricks/road markings)."
                )
    except Exception:
        pass

    # Score proportionally — never accuse definitively!
    score = 94.0
    if compression_anomaly:
        score -= 22.0
    if "local_noise_inconsistency" in indicators:
        score -= 14.0
    if copy_move_suspicion:
        score -= 26.0
    score = round(max(20.0, min(100.0, score)), 2)

    if not indicators:
        status, risk_level = "PASS", "low"
        explanation = (
            "No strong ELA, noise-variance, or copy-move anomalies flagged. "
            "Heuristic screening cannot conclusively rule out all edits or AI generation."
        )
    elif len(indicators) == 1 and not copy_move_suspicion:
        status, risk_level = "WARNING", "low"
        explanation = " ".join(notes) + " Indicator is heuristic only — do not reject solely on this check."
    else:
        status, risk_level = "SUSPICIOUS", "medium"
        explanation = " ".join(notes) + " Multiple forensic heuristics fired; manual officer inspection recommended."

    return {
        "status": status,
        "score": score,
        "manipulation_screening_completed": True,
        "suspicious_editing_indicators": indicators,
        "copy_move_suspicion": copy_move_suspicion,
        "compression_anomaly": compression_anomaly,
        "ela_mean": round(ela_mean, 2),
        "ela_block_ratio": round(ela_block_ratio, 2),
        "noise_ratio": round(noise_ratio, 2),
        "copy_move_matches": copy_move_matches,
        "forensic_risk_level": risk_level,
        "screening_explanation": explanation,
    }
