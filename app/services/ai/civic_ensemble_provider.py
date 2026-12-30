"""Local OpenCV + scikit-learn Voting Ensemble AI Vision Provider integrated from AI-SERVICES."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np

from app.services.ai.base import (
    PROMPT_VERSION,
    AIGeneratedDetector,
    AIProvider,
    AISkippedError,
    NoOpAIGeneratedDetector,
    VisionResult,
)
from app.services.ai.civic_features import (
    compute_visual_content_stats,
    compute_visual_quality,
    extract_features,
)
from app.services.ai.routing_recommender import resolve_department_info

logger = logging.getLogger("go24.ai.ensemble")

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent.parent

FINE_TO_COARSE_CATEGORY: Dict[str, str] = {
    "pothole": "pothole",
    "broken road": "pothole",
    "road crack": "pothole",
    "garbage dump": "garbage",
    "open manhole": "other",
    "waterlogging": "other",
}

ISSUE_SEVERITY_TO_GO24: Dict[str, str] = {
    "open manhole": "high",
    "waterlogging": "high",
    "broken road": "high",
    "pothole": "high",
    "garbage dump": "medium",
    "road crack": "medium",
    "other": "low",
}

ISSUE_SEVERITY_LABELS: Dict[str, str] = {
    "open manhole": "CRITICAL",
    "waterlogging": "HIGH",
    "broken road": "HIGH",
    "pothole": "HIGH",
    "garbage dump": "MEDIUM",
    "road crack": "MEDIUM",
    "other": "LOW",
}

ISSUE_LABELS: Dict[str, str] = {
    "broken road": "Broken Road Surface",
    "garbage dump": "Illegal Garbage Dump",
    "open manhole": "Open / Uncovered Manhole",
    "pothole": "Road Pothole",
    "road crack": "Road Surface Crack",
    "waterlogging": "Severe Waterlogging",
    "other": "Other Civic Issue",
}


def resolve_ensemble_model_path(configured_path: str) -> Path:
    p = Path(configured_path)
    if not p.is_absolute():
        p = BACKEND_ROOT / p
    return p


class CivicEnsembleProvider(AIProvider):
    """CPU-local OpenCV 821-dim + Voting Ensemble civic issue classifier."""

    is_external: bool = False

    def __init__(
        self,
        model_path: str = "models/ai_services/civic_issue_model.joblib",
        relevance_threshold: float = 0.35,
        max_concurrency: int = 2,
        max_queue: int = 16,
        timeout_seconds: int = 15,
        ai_generated_detector: Optional[AIGeneratedDetector] = None,
    ):
        self.configured_path = model_path
        self.relevance_threshold = float(relevance_threshold)
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_queue = max(1, int(max_queue))
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.ai_generated_detector: AIGeneratedDetector = (
            ai_generated_detector or NoOpAIGeneratedDetector()
        )

        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: Optional[str] = None
        self._artifact: Optional[Dict[str, Any]] = None
        self._metrics: Optional[Dict[str, Any]] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._semaphores: Dict[int, asyncio.Semaphore] = {}
        self._queued_or_running: int = 0
        self._queue_lock = threading.Lock()

        self._try_load()

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._artifact is not None

    @property
    def model_version(self) -> str:
        if not self._artifact:
            return "ensemble-unavailable"
        return "v0.4.0-civic_ensemble"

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
                resolved = resolve_ensemble_model_path(self.configured_path)
                if not resolved.exists():
                    self._loaded = False
                    self._load_error = "ensemble_model_missing"
                    return

                artifact = joblib.load(resolved)
                if not isinstance(artifact, dict) or "model" not in artifact or "classes" not in artifact:
                    self._loaded = False
                    self._load_error = "ensemble_artifact_invalid"
                    return

                metrics_path = resolved.parent / "metrics.json"
                if metrics_path.exists():
                    self._metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

                self._artifact = artifact
                self._executor = ThreadPoolExecutor(
                    max_workers=self.max_concurrency,
                    thread_name_prefix="go24-ensemble",
                )
                self._loaded = True
                self._load_error = None
                logger.info(
                    "Loaded civic ensemble model (%s, %d classes)",
                    self.model_version,
                    len(artifact["classes"]),
                )
            except Exception as exc:
                self._loaded = False
                self._artifact = None
                self._load_error = f"ensemble_load_failed:{type(exc).__name__}"
                logger.warning("Civic ensemble model unavailable (%s)", self._load_error)

    def _run_sync_inference(self, image_bytes: bytes) -> Tuple[Dict[str, Any], float]:
        if not self._artifact:
            raise AISkippedError(self._load_error or "ensemble_model_unavailable")

        os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
        t0 = time.perf_counter()
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("Unable to decode image bytes for ensemble inference")

        visual_stats = compute_visual_content_stats(bgr)
        visual_quality = compute_visual_quality(bgr)
        feats = extract_features(bgr).reshape(1, -1)

        model = self._artifact["model"]
        classes: List[str] = list(self._artifact["classes"])
        probs = model.predict_proba(feats)[0]

        ranked = sorted(
            [
                {
                    "fine_category": str(cls),
                    "label": ISSUE_LABELS.get(str(cls), str(cls).title()),
                    "confidence": round(float(prob), 4),
                }
                for cls, prob in zip(classes, probs)
            ],
            key=lambda x: x["confidence"],
            reverse=True,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ranked": ranked,
            "visual_stats": visual_stats,
            "visual_quality": visual_quality,
        }, latency_ms

    async def analyse(self, image_bytes: bytes, claimed_category: str) -> VisionResult:
        if not self.is_loaded or self._executor is None:
            raise AISkippedError(
                self._load_error or "ensemble_model_unavailable",
                model_version=self.model_version,
            )

        with self._queue_lock:
            if self._queued_or_running >= self.max_queue:
                raise AISkippedError("ensemble_queue_full", model_version=self.model_version)
            self._queued_or_running += 1

        try:
            sem = self._get_loop_semaphore()
            async with sem:
                loop = asyncio.get_running_loop()
                try:
                    raw_out, latency_ms = await asyncio.wait_for(
                        loop.run_in_executor(self._executor, self._run_sync_inference, image_bytes),
                        timeout=float(self.timeout_seconds),
                    )
                except asyncio.TimeoutError:
                    raise AISkippedError(
                        f"ensemble_inference_timeout_{self.timeout_seconds}s",
                        model_version=self.model_version,
                    )
        finally:
            with self._queue_lock:
                self._queued_or_running = max(0, self._queued_or_running - 1)

        ranked = raw_out["ranked"]
        visual_stats = raw_out["visual_stats"]
        visual_quality = raw_out["visual_quality"]

        top = ranked[0]
        fine_cat = top["fine_category"]
        top_conf = float(top["confidence"])

        # Relevance gate (blank/obstructed or low-confidence non-civic image)
        if (
            visual_stats["intensity_std"] < 8.0
            or visual_stats["laplacian_var"] < 12.0
            or visual_stats["edge_density"] < 0.005
        ):
            is_civic_issue = False
            relevance_reason = (
                "Frame lacks sufficient visual detail (blank, covered camera, or severely blurred image)."
            )
        elif top_conf < self.relevance_threshold:
            is_civic_issue = False
            relevance_reason = (
                f"Top prediction confidence ({top_conf:.1%}) is below relevance threshold "
                f"({self.relevance_threshold:.0%})."
            )
        else:
            is_civic_issue = True
            relevance_reason = f"Civic issue detected: {top['label']} ({top_conf:.1%})."

        if is_civic_issue:
            coarse_category = FINE_TO_COARSE_CATEGORY.get(fine_cat, "other")
            go24_severity = ISSUE_SEVERITY_TO_GO24.get(fine_cat, "medium")
            sev_badge = ISSUE_SEVERITY_LABELS.get(fine_cat, "MEDIUM")
            dept_info = resolve_department_info(fine_cat)
            scene_desc = (
                f"{top['label']} ({top_conf:.1%} confidence) • "
                f"Severity: {sev_badge} • Dept: {dept_info['code']} (SLA {dept_info['sla_hours']}h)"
            )
        else:
            coarse_category = "other"
            go24_severity = "pending"
            dept_info = resolve_department_info("other")
            scene_desc = relevance_reason

        # Aggregate fine-grained probabilities into Go-24 coarse categories for top_predictions
        coarse_probs: Dict[str, float] = {"pothole": 0.0, "garbage": 0.0, "other": 0.0}
        for item in ranked:
            c = FINE_TO_COARSE_CATEGORY.get(item["fine_category"], "other")
            coarse_probs[c] += float(item["confidence"])

        top_predictions = sorted(
            [
                {"category": k, "confidence": round(min(1.0, v), 4)}
                for k, v in coarse_probs.items()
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
            "Civic ensemble inference fine=%s coarse=%s conf=%.3f civic=%s latency_ms=%.1f",
            fine_cat,
            coarse_category,
            top_conf,
            is_civic_issue,
            latency_ms,
        )

        return VisionResult(
            category=coarse_category,  # type: ignore[arg-type]
            category_confidence=round(min(1.0, top_conf), 4),
            top_predictions=top_predictions,
            severity=go24_severity,  # type: ignore[arg-type]
            likely_ai_generated=ai_gen_flag,
            ai_generated_confidence=ai_gen_conf,
            scene_description=scene_desc,
            model_version=self.model_version,
            prompt_version=PROMPT_VERSION,
            is_simulated=False,
            is_pilot=False,
            fine_category=fine_cat,
            is_civic_issue=is_civic_issue,
            relevance_reason=relevance_reason,
            recommended_department=dept_info["code"],
            visual_quality=visual_quality,
        )
