"""Go-24 v0.5.0 Multi-Label Dual-Head ONNX Provider (Drop-in, Optional AI_PROVIDER='v05').

Solves garbage-on-road confusion and multi-issue scenes via ONE shared MobileNetV2-12 backbone
with 3 independent calibrated binary heads:
  - [0, 1]: no_pothole / pothole
  - [2, 3]: no_garbage / garbage
  - [4, 5]: not_other / other

Behavior:
  - Garbage on clean asphalt road -> Primary=GARBAGE, Scene=ROAD, Dept=SANITATION
  - Garbage beside a pothole     -> Multi-issue detected [GARBAGE, POTHOLE] (primary by higher score)
  - Clean road / street          -> is_civic_issue=False, NO_CIVIC_ISSUE
  - Unrelated photo              -> is_civic_issue=False, OTHER_UNSUPPORTED
  - Severity                     -> Decoupled UNCERTAIN ('pending') pending human-verified severity labels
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

logger = logging.getLogger("go24.ai.v05")

BACKEND_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_V05_DIR = BACKEND_ROOT / "ai" / "ml" / "exports" / "v0.5.0-go24-multilabel-dualhead"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax_pair(pair: np.ndarray, temperature: float) -> float:
    """Returns calibrated P(positive) for a 2-logit pair [neg, pos]."""
    z = pair / max(1e-4, float(temperature))
    z = z - np.max(z)
    e = np.exp(z)
    return float(e[1] / np.sum(e))


def _preprocess(image_bytes: bytes, spec: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, float], Dict[str, Any]]:
    resize_short = int(spec.get("resize_short_side", 256))
    crop_size = int(spec.get("crop_size", 224))
    max_side = int(spec.get("backend_max_side_px", 1600))
    jpeg_q = int(spec.get("backend_jpeg_quality", 80))
    mean = np.asarray(spec.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(spec.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)

    Image.MAX_IMAGE_PIXELS = 50_000_000
    with Image.open(io.BytesIO(image_bytes)) as im:
        im.load()
        img = ImageOps.exif_transpose(im).convert("RGB")
        # Mirror backend JPEG sanitization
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
        nw, nh = resize_short, max(crop_size, int(round(h * (resize_short / w))))
    else:
        nh, nw = resize_short, max(crop_size, int(round(w * (resize_short / h))))
    if (nw, nh) != (w, h):
        san = san.resize((nw, nh), Image.Resampling.BILINEAR)
    left = max(0, (san.width - crop_size) // 2)
    top = max(0, (san.height - crop_size) // 2)
    cropped = san.crop((left, top, left + crop_size, top + crop_size))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    normed = (arr - mean) / std
    nchw = np.ascontiguousarray(np.transpose(normed, (2, 0, 1))[None, ...], dtype=np.float32)
    return nchw, visual_stats, visual_quality


class Go24V05MultiLabelProvider(AIProvider):
    """Shared MobileNetV2-12 ONNX with 3 independent calibrated binary heads (pothole, garbage, other)."""

    is_external: bool = False

    def __init__(
        self,
        model_dir: Optional[str] = None,
        max_concurrency: int = 2,
        max_queue: int = 16,
        timeout_seconds: int = 10,
        ai_generated_detector: Optional[AIGeneratedDetector] = None,
    ):
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_V05_DIR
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
        return str(self._manifest.get("version") or "v0.5.0-unavailable")

    def _try_load(self) -> None:
        with self._lock:
            try:
                manifest_p = self.model_dir / "manifest.json"
                if not manifest_p.exists():
                    self._load_error = "v05_manifest_missing"
                    return
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                onnx_p = self.model_dir / manifest.get("onnx_filename", "model.onnx")
                if not onnx_p.exists() or _sha256_file(onnx_p) != manifest.get("onnx_sha256"):
                    self._load_error = "v05_model_hash_mismatch"
                    return
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                self._session = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
                self._manifest = manifest
                self._executor = ThreadPoolExecutor(max_workers=self.max_concurrency, thread_name_prefix="go24-v05")
                self._loaded = True
                self._load_error = None
                logger.info("Loaded Go-24 v0.5.0 multi-label ONNX model (%s)", self.model_version)
            except Exception as exc:
                self._loaded = False
                self._load_error = f"v05_load_failed:{type(exc).__name__}"
                logger.warning("Go-24 v0.5.0 model unavailable (%s)", self._load_error)

    def _get_loop_semaphore(self) -> asyncio.Semaphore:
        lid = id(asyncio.get_running_loop())
        if lid not in self._semaphores:
            self._semaphores[lid] = asyncio.Semaphore(self.max_concurrency)
        return self._semaphores[lid]

    def _run_sync(self, image_bytes: bytes) -> Tuple[Dict[str, Any], float]:
        if not self._session:
            raise AISkippedError(self._load_error or "v05_unavailable", model_version=self.model_version)
        t0 = time.perf_counter()
        arr, stats, quality = _preprocess(image_bytes, self._manifest.get("preprocessing", {}))
        logits = np.asarray(self._session.run(None, {self._input_name: arr})[0], dtype=np.float32)[0]
        if logits.shape != (6,) or not np.all(np.isfinite(logits)):
            raise ValueError(f"Invalid v0.5.0 logits shape {logits.shape}")
        th = self._manifest.get("thresholds", {})
        p_pot = _softmax_pair(logits[0:2], float(th.get("pothole_temperature", 1.0)))
        p_gar = _softmax_pair(logits[2:4], float(th.get("garbage_temperature", 1.0)))
        p_oth = _softmax_pair(logits[4:6], float(th.get("other_temperature", 1.0)))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "p_pothole": p_pot,
            "p_garbage": p_gar,
            "p_other": p_oth,
            "stats": stats,
            "quality": quality,
        }, latency_ms

    async def analyse(self, image_bytes: bytes, claimed_category: str) -> VisionResult:
        if not self.is_loaded or self._executor is None:
            raise AISkippedError(self._load_error or "v05_unavailable", model_version=self.model_version)
        with self._queue_lock:
            if self._queued_or_running >= self.max_queue:
                raise AISkippedError("v05_queue_full", model_version=self.model_version)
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

        th = self._manifest.get("thresholds", {})
        th_p = float(th.get("pothole_threshold", 0.5))
        th_g = float(th.get("garbage_threshold", 0.5))
        th_o = float(th.get("other_threshold", 0.5))

        pg, pp, po = raw["p_garbage"], raw["p_pothole"], raw["p_other"]
        stats, quality = raw["stats"], raw["quality"]

        low_detail = (
            stats["intensity_std"] < 8.0
            or stats["laplacian_var"] < 12.0
            or stats["edge_density"] < 0.005
        )
        detected: List[str] = []
        if not low_detail:
            if pg >= th_g:
                detected.append("garbage")
            if pp >= th_p:
                detected.append("pothole")

        if low_detail:
            category = "other"
            fine_cat = "unusable_image"
            conf = 0.0
            is_civic = False
            dept_code = None
            reason = "Insufficient visual detail (blank, covered camera, or severe blur)."
        elif detected == ["garbage", "pothole"]:
            # Multi-issue scene! Pick higher calibrated probability as primary, report BOTH in description.
            category = "garbage" if pg >= pp else "pothole"
            fine_cat = "multi_issue_garbage_and_pothole"
            conf = max(pg, pp)
            is_civic = True
            dept_code = resolve_department_info(category)["code"]
            reason = (
                f"Multiple issues detected: garbage ({pg:.1%}) and pothole ({pp:.1%}). "
                f"Primary: {category.upper()} — officer should review both independently."
            )
        elif detected == ["garbage"]:
            category = "garbage"
            fine_cat = "garbage_accumulation"
            conf = pg
            is_civic = True
            dept_code = resolve_department_info("garbage")["code"]
            reason = f"Garbage accumulation detected ({pg:.1%}); routed to {dept_code}."
        elif detected == ["pothole"]:
            category = "pothole"
            fine_cat = "pothole"
            conf = pp
            is_civic = True
            dept_code = resolve_department_info("pothole")["code"]
            reason = f"Road pothole detected ({pp:.1%}); routed to {dept_code}."
        elif po >= th_o:
            category = "other"
            fine_cat = "unsupported_non_civic"
            conf = po
            is_civic = False
            dept_code = None
            reason = f"Unrelated / unsupported image ({po:.1%})."
        else:
            category = "other"
            fine_cat = "no_civic_issue"
            conf = round(1.0 - max(pg, pp), 4)
            is_civic = False
            dept_code = None
            reason = "No pothole or garbage accumulation detected (clean road/scene)."

        top_predictions = sorted(
            [
                {"category": "pothole", "confidence": round(pp, 4)},
                {"category": "garbage", "confidence": round(pg, 4)},
                {"category": "other", "confidence": round(max(po, 1.0 - max(pp, pg)), 4)},
            ],
            key=lambda x: x["confidence"],
            reverse=True,
        )[:2]

        ai_gen_flag: Optional[bool] = None
        ai_gen_conf = 0.0
        det_res = await self.ai_generated_detector.detect(image_bytes)
        if det_res is not None:
            ai_gen_flag, ai_gen_conf, _ = det_res

        logger.info(
            "v0.5.0 multi-label inference cat=%s fine=%s pg=%.3f pp=%.3f po=%.3f latency=%.1fms",
            category, fine_cat, pg, pp, po, latency_ms,
        )

        # Severity is ALWAYS 'pending' (UNCERTAIN) — never hard-coded from category!
        return VisionResult(
            category=category,  # type: ignore[arg-type]
            category_confidence=round(min(1.0, max(0.0, conf)), 4),
            top_predictions=top_predictions,
            severity="pending",
            likely_ai_generated=ai_gen_flag,
            ai_generated_confidence=ai_gen_conf,
            scene_description=f"{reason} Severity: UNCERTAIN (officer to assess).",
            model_version=self.model_version,
            prompt_version=PROMPT_VERSION,
            is_simulated=False,
            is_pilot=False,
            fine_category=fine_cat,
            is_civic_issue=is_civic,
            relevance_reason=reason,
            recommended_department=dept_code,
            visual_quality=quality,
        )
