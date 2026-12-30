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

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from app.core.config import settings
from app.services.ai.base import (
    PROMPT_VERSION,
    AIGeneratedDetector,
    AIProvider,
    AISkippedError,
    NoOpAIGeneratedDetector,
    VisionResult,
)

logger = logging.getLogger("go24.ai.local")

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def resolve_model_dir(configured_dir: str) -> Path:
    """Resolves either a pointer file (`models/current` containing version name) or direct directory."""
    p = Path(configured_dir)
    if not p.is_absolute():
        p = BACKEND_ROOT / p
    if p.is_file():
        version_name = p.read_text(encoding="utf-8").strip()
        return p.parent / version_name
    return p


def preprocess_image_bytes(image_bytes: bytes, spec: Dict[str, Any]) -> np.ndarray:
    """Applies the manifest preprocessing transform identically to training (`train/val/test`)."""
    resize_short = int(spec.get("resize_short_side", 256))
    crop_size = int(spec.get("crop_size", 224))
    mean = np.asarray(spec.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(spec.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)

    Image.MAX_IMAGE_PIXELS = 50_000_000
    with Image.open(io.BytesIO(image_bytes)) as im:
        im.load()
        img = ImageOps.exif_transpose(im).convert("RGB")

    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image dimensions")

    if w < h:
        new_w = resize_short
        new_h = max(crop_size, int(round(h * (resize_short / w))))
    else:
        new_h = resize_short
        new_w = max(crop_size, int(round(w * (resize_short / h))))

    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    left = max(0, (img.width - crop_size) // 2)
    top = max(0, (img.height - crop_size) // 2)
    cropped = img.crop((left, top, left + crop_size, top + crop_size))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    normed = (arr - mean) / std
    nchw = np.transpose(normed, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax_calibrated(logits: np.ndarray, temperature: float) -> np.ndarray:
    t = max(1e-4, float(temperature))
    scaled = logits / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class LocalVisionProvider(AIProvider):
    """Local CPU ONNX Runtime civic photo classifier with SHA-256 verification and concurrency guard."""

    is_external: bool = False

    def __init__(
        self,
        model_dir: str = "models/current",
        max_concurrency: int = 2,
        max_queue: int = 16,
        timeout_seconds: int = 5,
        ai_generated_detector: Optional[AIGeneratedDetector] = None,
    ):
        self.configured_dir = model_dir
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_queue = max(1, int(max_queue))
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.ai_generated_detector: AIGeneratedDetector = (
            ai_generated_detector or NoOpAIGeneratedDetector()
        )

        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: Optional[str] = None
        self._manifest: Dict[str, Any] = {}
        self._session: Optional[ort.InferenceSession] = None
        self._input_name: str = "input"
        self._executor: Optional[ThreadPoolExecutor] = None
        self._semaphores: Dict[int, asyncio.Semaphore] = {}
        self._queued_or_running: int = 0
        self._queue_lock = threading.Lock()

        # Runtime load on initialization without raising if model is absent
        self._try_load()

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._session is not None

    @property
    def model_version(self) -> str:
        return str(self._manifest.get("version") or "local-unavailable")

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def _get_loop_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        lid = id(loop)
        sem = self._semaphores.get(lid)
        if sem is None:
            sem = asyncio.Semaphore(self.max_concurrency)
            self._semaphores[lid] = sem
        return sem

    def _try_load(self) -> None:
        with self._lock:
            try:
                resolved = resolve_model_dir(self.configured_dir)
                manifest_path = resolved / "manifest.json"
                if not manifest_path.exists():
                    self._loaded = False
                    self._load_error = "local_model_missing"
                    return

                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                onnx_rel = manifest.get("onnx_filename", "model.onnx")
                onnx_path = resolved / onnx_rel
                expected_sha = manifest.get("onnx_sha256")
                labels = manifest.get("labels")
                if (
                    not onnx_path.exists()
                    or not expected_sha
                    or not isinstance(labels, list)
                    or len(labels) < 2
                ):
                    self._loaded = False
                    self._load_error = "local_manifest_invalid"
                    return

                actual_sha = _sha256_file(onnx_path)
                if actual_sha != expected_sha:
                    self._loaded = False
                    self._load_error = "local_model_hash_mismatch"
                    logger.error("Refusing to load ONNX model: manifest SHA-256 mismatch")
                    return

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                inputs = session.get_inputs()
                if not inputs:
                    self._loaded = False
                    self._load_error = "local_model_invalid_inputs"
                    return

                self._session = session
                self._input_name = inputs[0].name
                self._manifest = manifest
                self._executor = ThreadPoolExecutor(
                    max_workers=self.max_concurrency,
                    thread_name_prefix="go24-onnx",
                )
                self._loaded = True
                self._load_error = None
                logger.info("Loaded local ONNX vision model version=%s", self.model_version)
            except Exception as exc:
                self._loaded = False
                self._session = None
                self._load_error = f"local_model_load_failed:{type(exc).__name__}"
                logger.warning("Local ONNX model unavailable (%s)", self._load_error)

    def _run_sync_inference(self, image_bytes: bytes) -> Tuple[np.ndarray, float]:
        if not self._session or not self._manifest:
            raise AISkippedError(self._load_error or "local_model_unavailable")

        t0 = time.perf_counter()
        arr = preprocess_image_bytes(image_bytes, self._manifest.get("preprocessing", {}))
        outputs = self._session.run(None, {self._input_name: arr})
        if not outputs:
            raise ValueError("ONNX model returned zero outputs")

        logits = np.asarray(outputs[0], dtype=np.float32)
        expected_classes = len(self._manifest.get("labels", []))
        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != expected_classes:
            raise ValueError(f"Invalid ONNX output shape {logits.shape}, expected (1, {expected_classes})")
        if not np.all(np.isfinite(logits)):
            raise ValueError("ONNX model produced non-finite logits")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return logits, elapsed_ms

    async def analyse(self, image_bytes: bytes, claimed_category: str) -> VisionResult:
        if not self.is_loaded:
            raise AISkippedError(
                self._load_error or "local_model_unavailable",
                model_version=self.model_version,
            )

        with self._queue_lock:
            if self._queued_or_running >= self.max_queue:
                raise AISkippedError("local_queue_full", model_version=self.model_version)
            self._queued_or_running += 1

        try:
            sem = self._get_loop_semaphore()
            async with sem:
                loop = asyncio.get_running_loop()
                logits, elapsed_ms = await asyncio.wait_for(
                    loop.run_in_executor(self._executor, self._run_sync_inference, image_bytes),
                    timeout=self.timeout_seconds,
                )
        finally:
            with self._queue_lock:
                self._queued_or_running = max(0, self._queued_or_running - 1)

        labels: List[str] = list(self._manifest["labels"])
        temperature = float(self._manifest.get("temperature", 1.0))
        probs = _softmax_calibrated(logits, temperature=temperature)[0]

        ranked = sorted(
            [
                {"category": labels[i], "confidence": round(float(probs[i]), 4)}
                for i in range(len(labels))
            ],
            key=lambda item: item["confidence"],
            reverse=True,
        )

        top1 = ranked[0]
        top_category = top1["category"]
        top_conf = float(top1["confidence"])

        # Open-set safeguard: abstain to "other" if top-1 confidence or top-1/top-2 margin is too weak
        thresholds = self._manifest.get("thresholds", {})
        open_set_cut = float(thresholds.get("open_set_reject_confidence", 0.0))
        open_set_margin = float(thresholds.get("open_set_min_margin", 0.0))
        top2_conf = float(ranked[1]["confidence"]) if len(ranked) > 1 else 0.0
        margin = top_conf - top2_conf
        if "other" in labels and top_category != "other":
            if (open_set_cut > 0.0 and top_conf < open_set_cut) or (
                open_set_margin > 0.0 and margin < open_set_margin
            ):
                top_category = "other"

        likely_ai_gen: Optional[bool] = None
        ai_gen_conf = 0.0
        det_res = await self.ai_generated_detector.detect(image_bytes)
        if det_res is not None:
            likely_ai_gen, ai_gen_conf, _ = det_res

        mismatch_thresh = thresholds.get("mismatch_confidence")
        logger.debug(
            "Local ONNX inference version=%s top1=%s (%.3f) latency_ms=%.1f",
            self.model_version,
            top_category,
            top_conf,
            elapsed_ms,
        )

        return VisionResult(
            category=top_category,  # type: ignore[arg-type]
            category_confidence=top_conf,
            top_predictions=ranked[:2],
            severity="pending",
            likely_ai_generated=likely_ai_gen,
            ai_generated_confidence=ai_gen_conf,
            scene_description=None,
            model_version=self.model_version,
            prompt_version=PROMPT_VERSION,
            dataset_hash=self._manifest.get("dataset_sha256"),
            mismatch_threshold=float(mismatch_thresh) if mismatch_thresh is not None else None,
            is_simulated=False,
            is_pilot=bool(
                settings.AI_PILOT_ADVISORY or self._manifest.get("is_pilot", False)
            ),
        )
