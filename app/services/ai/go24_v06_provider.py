"""Go-24 v0.6.0 Calibrated Road Defect Detection & Severity Provider (AI_PROVIDER='v06').

Fixes all 4 production failures found in the ML audit:
  1. Normal roads return NO_ROAD_DEFECT / is_civic_issue=False (never forced into pothole/crack).
  2. Small potholes are NOT hard-coded to HIGH severity — severity is decoupled via an
     honest, transparent relative visible damage area estimator (clearly marked heuristic,
     pending human-verified LOW/MEDIUM/HIGH ground truth; zero fake cm claims).
  3. Temperature-calibrated probabilities on validation logits (separate defect_presence_confidence,
     category_confidence, severity_confidence=None, and uncertainty_status).
  4. Distinguishes POTHOLE, ROAD_CRACK, ROAD_SURFACE_DAMAGE, GARBAGE, NO_ROAD_DEFECT,
     OTHER_UNSUPPORTED, and blurry/dark UNCERTAIN frames.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from app.services.ai.base import (
    PROMPT_VERSION,
    AIGeneratedDetector,
    AIProvider,
    AISkippedError,
    NoOpAIGeneratedDetector,
    VisionResult,
)
from app.services.ai.civic_features import compute_visual_content_stats, compute_visual_quality
from app.services.ai.routing_recommender import resolve_department_info

logger = logging.getLogger("go24.ai.v06")

BACKEND_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_V06_DIR = BACKEND_ROOT / "ai" / "ml" / "exports" / "v0.6.0-go24-road-defect-suite"

FINE_TO_COARSE: Dict[str, str] = {
    "pothole": "pothole",
    "road_crack": "pothole",
    "road_surface_damage": "pothole",
    "garbage": "garbage",
    "no_road_defect": "other",
    "other_unsupported": "other",
}

FINE_LABELS: Dict[str, str] = {
    "pothole": "Road Pothole",
    "road_crack": "Road Crack",
    "road_surface_damage": "Road Surface Damage",
    "garbage": "Garbage / Solid Waste",
    "no_road_defect": "No Issue Detected (Normal Road)",
    "other_unsupported": "No Road Issue (Unrelated Photo)",
    "uncertain_image": "Uncertain (Image Quality Too Low)",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / max(1e-4, float(temperature))
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def _preprocess(image_bytes: bytes, spec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], Dict[str, Any]]:
    rs = int(spec.get("resize_short_side", 256))
    cs = int(spec.get("crop_size", 224))
    max_side = int(spec.get("backend_max_side_px", 1600))
    jpeg_q = int(spec.get("backend_jpeg_quality", 80))
    mean = np.asarray(spec.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(spec.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)

    Image.MAX_IMAGE_PIXELS = 50_000_000
    with Image.open(io.BytesIO(image_bytes)) as im:
        im.load()
        img = ImageOps.exif_transpose(im).convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        san = Image.open(buf).convert("RGB")
        san.load()

    bgr = cv2.cvtColor(np.asarray(san), cv2.COLOR_RGB2BGR)
    visual_stats = compute_visual_content_stats(bgr)
    visual_quality = compute_visual_quality(bgr)

    w, h = san.size
    if w < h:
        nw, nh = rs, max(cs, int(round(h * (rs / w))))
    else:
        nh, nw = rs, max(cs, int(round(w * (rs / h))))
    if (nw, nh) != (w, h):
        san = san.resize((nw, nh), Image.Resampling.BILINEAR)
    left = max(0, (san.width - cs) // 2)
    top = max(0, (san.height - cs) // 2)
    crop = san.crop((left, top, left + cs, top + cs))
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    normed = (arr - mean) / std
    nchw = np.ascontiguousarray(np.transpose(normed, (2, 0, 1))[None, ...], dtype=np.float32)
    return nchw, bgr, visual_stats, visual_quality


def estimate_relative_damage_severity(
    bgr: np.ndarray,
    fine_category: str,
    visual_quality: Dict[str, Any],
) -> Tuple[str, str, Dict[str, Any]]:
    """Category-decoupled relative visible damage area heuristic (NO hard-coded HIGH, NO cm claims).

    Returns (go24_severity: low|medium|high|pending, severity_source, evidence_dict).
    Explicitly marked heuristic pending human-verified LOW/MEDIUM/HIGH ground truth.
    """
    if fine_category in ("no_road_defect", "other_unsupported"):
        return "pending", "not_applicable_no_defect", {"label": "NOT_APPLICABLE"}

    if fine_category == "garbage":
        return "pending", "pending_verified_severity_labels", {
            "label": "UNCERTAIN",
            "note": "No human-verified garbage volume labels exist; officer to set severity.",
        }

    if visual_quality.get("is_blurry") or visual_quality.get("is_underexposed"):
        return "pending", "uncertain_poor_image_quality", {
            "label": "UNCERTAIN",
            "note": "Image quality too blurry/dark to grade relative defect size reliably.",
        }

    # Resize working frame for consistent spatial filtering across phone resolutions
    h, w = bgr.shape[:2]
    scale = 320.0 / max(1, min(h, w))
    work = cv2.resize(bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    wh, ww = gray.shape[:2]
    # Focus on road ROI (lower 78% excludes most sky/buildings)
    roi = gray[int(wh * 0.22):, :]
    roi_pixels = float(max(1, roi.size))

    # Local background road luminance baseline (large median blur + road-ROI border median).
    # Without the border baseline, potholes wider than the 51px median kernel swallow their
    # own background reference and collapse toward 0% area (misclassifying huge potholes as LOW).
    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    local_bg = cv2.medianBlur(blur, 51)
    if fine_category == "pothole":
        mw = max(4, int(roi.shape[1] * 0.12))
        mh = max(4, int(roi.shape[0] * 0.12))
        border_px = np.concatenate([
            blur[:mh, :].ravel(),
            blur[:, :mw].ravel(),
            blur[:, -mw:].ravel(),
        ])
        border_med = int(np.median(border_px))
        # Only lift the local baseline when the 51px median window itself was swallowed
        # by a huge dark crater (leaving normal-road shading and medium potholes unchanged).
        swallowed = local_bg < max(0, border_med - 40)
        bg = np.where(swallowed, np.full_like(local_bg, border_med), local_bg)
    else:
        bg = local_bg
    darker = np.clip(bg.astype(np.int16) - blur.astype(np.int16), 0, 255).astype(np.uint8)
    edges = cv2.Canny(blur, 60, 150)

    if fine_category == "pothole":
        # Dark depression cavity connected-components (excludes isolated 1-2px noise)
        _, mask = cv2.threshold(darker, 24, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        num_labels, _labels, stats_cc, _ = cv2.connectedComponentsWithStats(mask)
        min_cc = max(18, int(roi_pixels * 0.0005))
        defect_px = sum(int(stats_cc[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels) if stats_cc[i, cv2.CC_STAT_AREA] >= min_cc)
        area_pct = (defect_px / roi_pixels) * 100.0
        # Also combine edge density inside largest cavity region for fractured potholes
        largest_pct = (
            max([int(stats_cc[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels) if stats_cc[i, cv2.CC_STAT_AREA] >= min_cc], default=0)
            / roi_pixels
        ) * 100.0
        # Validation-set tertile cutoffs (p33=3.80%, p67=6.75% across 60 validation potholes;
        # clearly flagged heuristic pending human-verified severity ground truth).
        if area_pct < 3.80:
            sev, lbl = "low", "LOW"
        elif area_pct < 6.75:
            sev, lbl = "medium", "MEDIUM"
        else:
            sev, lbl = "high", "HIGH"
        return sev, "visual_relative_area_heuristic_pending_verified_labels", {
            "label": lbl,
            "relative_defect_area_pct": round(area_pct, 2),
            "largest_region_pct": round(largest_pct, 2),
            "note": (
                "Estimated from relative visible road-depression area (NOT real-world cm depth). "
                "Pending human-verified severity labels; officer assessment is authoritative."
            ),
        }

    if fine_category == "road_crack":
        _, dark_lines = cv2.threshold(darker, 18, 255, cv2.THRESH_BINARY)
        crack_px = int(np.sum((dark_lines > 0) & (edges > 0)))
        edge_pct = (float(np.sum(edges > 0)) / roi_pixels) * 100.0
        crack_pct = (crack_px / roi_pixels) * 100.0
        # Pure dark-line crack intersection density (avoids asphalt-grain edge noise).
        # Validation-set tertile cutoffs (p33=1.48%, p67=3.09% across 50 validation cracks;
        # clearly flagged heuristic pending human-verified severity ground truth).
        if crack_pct < 1.48:
            sev, lbl = "low", "LOW"
        elif crack_pct < 3.09:
            sev, lbl = "medium", "MEDIUM"
        else:
            sev, lbl = "high", "HIGH"
        return sev, "visual_relative_area_heuristic_pending_verified_labels", {
            "label": lbl,
            "crack_density_pct": round(crack_pct, 2),
            "edge_density_pct": round(edge_pct, 2),
            "note": (
                "Estimated from visible crack density in road region (NOT measured width/depth). "
                "Pending human-verified severity labels; officer assessment is authoritative."
            ),
        }

    # road_surface_damage (broken road)
    lap = cv2.Laplacian(blur, cv2.CV_32F)
    rough_mask = (np.abs(lap) > 22.0).astype(np.uint8)
    rough_pct = (float(np.sum(rough_mask)) / roi_pixels) * 100.0
    if rough_pct < 6.0:
        sev, lbl = "low", "LOW"
    elif rough_pct < 15.0:
        sev, lbl = "medium", "MEDIUM"
    else:
        sev, lbl = "high", "HIGH"
    return sev, "visual_relative_area_heuristic_pending_verified_labels", {
        "label": lbl,
        "surface_roughness_pct": round(rough_pct, 2),
        "note": (
            "Estimated from visible surface-damage texture fraction. "
            "Pending human-verified severity labels; officer assessment is authoritative."
        ),
    }


class Go24V06Provider(AIProvider):
    """Calibrated 6-class MobileNetV2-12 ONNX road-defect detector & classifier."""

    is_external: bool = False

    def __init__(
        self,
        model_dir: Optional[str] = None,
        max_concurrency: int = 2,
        max_queue: int = 16,
        timeout_seconds: int = 12,
        ai_generated_detector: Optional[AIGeneratedDetector] = None,
    ):
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_V06_DIR
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_queue = max(1, int(max_queue))
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.ai_generated_detector = ai_generated_detector or NoOpAIGeneratedDetector()

        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: Optional[str] = None
        self._manifest: Dict[str, Any] = {}
        self._session: Optional[ort.InferenceSession] = None
        self._input_name: str = "input"
        self._executor: Optional[ThreadPoolExecutor] = None
        self._semaphores: Dict[int, asyncio.Semaphore] = {}
        self._queued_or_running = 0
        self._queue_lock = threading.Lock()
        self._try_load()

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._session is not None

    @property
    def model_version(self) -> str:
        return str(self._manifest.get("version") or "v0.6.0-unavailable")

    def _try_load(self) -> None:
        with self._lock:
            try:
                manifest_p = self.model_dir / "manifest.json"
                if not manifest_p.exists():
                    self._load_error = "v06_manifest_missing"
                    return
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                onnx_p = self.model_dir / manifest.get("onnx_filename", "model.onnx")
                if not onnx_p.exists() or _sha256_file(onnx_p) != manifest.get("onnx_sha256"):
                    self._load_error = "v06_model_hash_mismatch"
                    return
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                self._session = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
                self._manifest = manifest
                self._executor = ThreadPoolExecutor(max_workers=self.max_concurrency, thread_name_prefix="go24-v06")
                self._loaded = True
                self._load_error = None
                logger.info("Loaded Go-24 v0.6.0 model (%s, %s)", self.model_version, manifest.get("arch"))
            except Exception as exc:
                self._loaded = False
                self._load_error = f"v06_load_failed:{type(exc).__name__}"
                logger.warning("Go-24 v0.6.0 model unavailable (%s)", self._load_error)

    def _get_loop_semaphore(self) -> asyncio.Semaphore:
        lid = id(asyncio.get_running_loop())
        if lid not in self._semaphores:
            self._semaphores[lid] = asyncio.Semaphore(self.max_concurrency)
        return self._semaphores[lid]

    def _run_sync(self, image_bytes: bytes) -> Tuple[Dict[str, Any], float]:
        if not self._session:
            raise AISkippedError(self._load_error or "v06_unavailable", model_version=self.model_version)
        t0 = time.perf_counter()
        arr, bgr, stats, quality = _preprocess(image_bytes, self._manifest.get("preprocessing", {}))
        logits = np.asarray(self._session.run(None, {self._input_name: arr})[0], dtype=np.float32)[0]
        if not np.all(np.isfinite(logits)):
            raise ValueError("Non-finite logits from v0.6.0 ONNX model")
        temp = float(self._manifest.get("temperature", 1.0))
        probs = _softmax(logits, temp)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {"probs": probs, "bgr": bgr, "stats": stats, "quality": quality}, latency_ms

    async def analyse(self, image_bytes: bytes, claimed_category: str) -> VisionResult:
        if not self.is_loaded or self._executor is None:
            raise AISkippedError(self._load_error or "v06_unavailable", model_version=self.model_version)
        with self._queue_lock:
            if self._queued_or_running >= self.max_queue:
                raise AISkippedError("v06_queue_full", model_version=self.model_version)
            self._queued_or_running += 1
        try:
            async with self._get_loop_semaphore():
                raw, latency_ms = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(self._executor, self._run_sync, image_bytes),
                    timeout=float(self.timeout_seconds),
                )
        finally:
            with self._queue_lock:
                self._queued_or_running = max(0, self._queued_or_running - 1)

        labels: List[str] = list(self._manifest.get("labels", []))
        defect_idxs: List[int] = list(self._manifest.get("defect_indices", [1, 2, 3]))
        th = self._manifest.get("thresholds", {})
        defect_th = float(th.get("defect_presence_threshold", 0.55))
        accept_conf = float(th.get("accept_confidence", 0.55))
        uncertain_conf = float(th.get("uncertain_confidence", 0.40))

        probs: np.ndarray = raw["probs"]
        bgr: np.ndarray = raw["bgr"]
        stats = raw["stats"]
        quality = raw["quality"]

        low_detail = (
            stats["intensity_std"] < 8.0
            or stats["laplacian_var"] < 15.0
            or stats["edge_density"] < 0.005
            or bool(quality.get("blur_score") is not None and quality["blur_score"] < 25.0)
        )

        p_map = {labels[i]: float(probs[i]) for i in range(len(labels))}
        p_defect = float(np.sum(probs[defect_idxs]))
        p_no_defect = float(p_map.get("no_road_defect", 0.0))
        p_garbage = float(p_map.get("garbage", 0.0))
        p_other = float(p_map.get("other_unsupported", 0.0))
        top_idx = int(np.argmax(probs))
        top_cls = labels[top_idx]
        top_prob = float(probs[top_idx])

        # Stage 1: Explicit Defect Presence / Civic Issue Gate (NEVER uses argmax over defects!)
        if low_detail:
            defect_presence_status = "UNCERTAIN"
            defect_presence_conf = round(1.0 - max(p_defect, p_no_defect), 4)
            fine_cat = "uncertain_image"
            coarse_cat = "other"
            cat_conf = top_prob
            is_civic = False
            dept_code = None
            uncertainty_status = "LOW_QUALITY_IMAGE"
            reason = "Image is too blurry, dark, or lacks sufficient detail. Please upload a clearer photo."
        elif top_cls == "other_unsupported" and p_other >= uncertain_conf and p_defect < defect_th and p_garbage < accept_conf:
            defect_presence_status = "NO_ROAD_DEFECT"
            defect_presence_conf = round(p_other, 4)
            fine_cat = "other_unsupported"
            coarse_cat = "other"
            cat_conf = p_other
            is_civic = False
            dept_code = None
            uncertainty_status = "CONFIDENT" if p_other >= accept_conf else "BORDERLINE"
            reason = f"No road defect or supported civic issue detected (unrelated photo, {p_other:.1%})."
        elif p_garbage >= accept_conf and p_garbage >= p_defect:
            defect_presence_status = "NO_ROAD_DEFECT"
            defect_presence_conf = round(1.0 - p_defect, 4)
            fine_cat = "garbage"
            coarse_cat = "garbage"
            cat_conf = p_garbage
            is_civic = True
            dept_code = resolve_department_info("garbage dump")["code"]
            uncertainty_status = "CONFIDENT"
            reason = f"Garbage / solid waste detected ({p_garbage:.1%}); routed to {dept_code}."
        elif p_defect >= defect_th:
            # Stage 2: Classify ONLY among road defect categories!
            best_def_i = max(defect_idxs, key=lambda idx: float(probs[idx]))
            fine_cat = labels[best_def_i]
            coarse_cat = FINE_TO_COARSE.get(fine_cat, "pothole")
            fine_conf = float(probs[best_def_i])
            # Match coarse Detected Class confidence with coarse top_predictions["pothole"] (= p_defect)
            # so the UI never displays conflicting Pothole percentages!
            cat_conf = p_defect
            defect_presence_status = "ROAD_DEFECT_PRESENT"
            defect_presence_conf = round(p_defect, 4)
            is_civic = True
            dept_key = {"pothole": "pothole", "road_crack": "road crack", "road_surface_damage": "broken road"}.get(fine_cat, "pothole")
            dept_code = resolve_department_info(dept_key)["code"]
            uncertainty_status = "CONFIDENT" if fine_conf >= accept_conf else "BORDERLINE"
            reason = f"{FINE_LABELS.get(fine_cat, fine_cat)} detected ({fine_conf:.1%} sub-class conf, {p_defect:.1%} road-defect presence)."
        elif p_no_defect >= uncertain_conf and p_defect < defect_th:
            defect_presence_status = "NO_ROAD_DEFECT"
            defect_presence_conf = round(p_no_defect, 4)
            fine_cat = "no_road_defect"
            coarse_cat = "other"
            cat_conf = p_no_defect
            is_civic = False
            dept_code = None
            uncertainty_status = "CONFIDENT" if p_no_defect >= accept_conf else "BORDERLINE"
            reason = f"No road defect detected (normal road / clean scene, {p_no_defect:.1%})."
        else:
            defect_presence_status = "UNCERTAIN"
            defect_presence_conf = round(p_defect, 4)
            fine_cat = "uncertain_image"
            coarse_cat = "other"
            cat_conf = top_prob
            is_civic = False
            dept_code = None
            uncertainty_status = "BORDERLINE"
            reason = (
                f"Visual evidence is inconclusive (defect={p_defect:.1%}, normal={p_no_defect:.1%}, "
                f"garbage={p_garbage:.1%}). Officer review or a clearer photo is recommended."
            )

        # Separate, category-decoupled severity estimate (NO hard-coded HIGH, NO cm claims)
        go24_sev, sev_source, sev_evidence = estimate_relative_damage_severity(bgr, fine_cat, quality)

        # Build coarse top predictions for backward compatibility
        coarse_probs = {
            "pothole": round(p_defect, 4),
            "garbage": round(p_garbage, 4),
            "other": round(min(1.0, p_no_defect + p_other), 4),
        }
        top_predictions = sorted(
            [{"category": k, "confidence": v} for k, v in coarse_probs.items()],
            key=lambda x: x["confidence"],
            reverse=True,
        )[:2]

        ai_gen_flag: Optional[bool] = None
        ai_gen_conf = 0.0
        det_res = await self.ai_generated_detector.detect(image_bytes)
        if det_res is not None:
            ai_gen_flag, ai_gen_conf, _ = det_res

        sev_label = sev_evidence.get("label", "UNCERTAIN")
        scene_desc = f"{FINE_LABELS.get(fine_cat, fine_cat)} • Presence: {defect_presence_status} • Severity: {sev_label}"
        if dept_code:
            scene_desc += f" • Dept: {dept_code}"

        logger.info(
            "v0.6.0 inference status=%s fine=%s p_def=%.3f p_no=%.3f p_gar=%.3f p_oth=%.3f sev=%s latency=%.1fms",
            defect_presence_status, fine_cat, p_defect, p_no_defect, p_garbage, p_other, go24_sev, latency_ms,
        )

        return VisionResult(
            category=coarse_cat,  # type: ignore[arg-type]
            category_confidence=round(min(1.0, max(0.0, cat_conf)), 4),
            top_predictions=top_predictions,
            severity=go24_sev,  # type: ignore[arg-type]
            likely_ai_generated=ai_gen_flag,
            ai_generated_confidence=ai_gen_conf,
            scene_description=scene_desc,
            model_version=self.model_version,
            prompt_version=PROMPT_VERSION,
            is_simulated=False,
            is_pilot=False,
            fine_category=fine_cat,
            is_civic_issue=is_civic,
            relevance_reason=reason,
            recommended_department=dept_code,
            visual_quality=quality,
            defect_presence_status=defect_presence_status,
            defect_presence_confidence=defect_presence_conf,
            severity_confidence=None,  # honest: heuristic pending human-verified severity labels
            severity_source=sev_source,
            severity_evidence=sev_evidence,
            uncertainty_status=uncertainty_status,
        )
