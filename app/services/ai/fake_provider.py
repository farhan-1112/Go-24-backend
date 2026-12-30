import asyncio
from typing import Optional

from app.services.ai.base import PROMPT_VERSION, AIProvider, VisionResult


class FakeAIProvider(AIProvider):
    """Deterministic fake provider for automated tests and offline development."""

    def __init__(
        self,
        model_version: str = "fake-vision-v1",
        default_severity: str = "medium",
        default_confidence: float = 0.90,
    ):
        self.model_version = model_version
        self.default_severity = default_severity
        self.default_confidence = default_confidence

        # Test control hooks
        self._next_result: Optional[VisionResult] = None
        self._should_fail: bool = False
        self._should_timeout: bool = False
        self._call_count: int = 0
        self._last_claimed_category: Optional[str] = None

    def set_next_result(self, result: VisionResult) -> None:
        self._next_result = result

    def set_should_fail(self, fail: bool = True) -> None:
        self._should_fail = fail

    def set_should_timeout(self, timeout: bool = True) -> None:
        self._should_timeout = timeout

    @property
    def call_count(self) -> int:
        return self._call_count

    def reset(self) -> None:
        self._next_result = None
        self._should_fail = False
        self._should_timeout = False
        self._call_count = 0
        self._last_claimed_category = None

    async def analyse(self, image_bytes: bytes, claimed_category: str) -> VisionResult:
        self._call_count += 1
        self._last_claimed_category = claimed_category

        if self._should_timeout:
            await asyncio.sleep(0.05)
            raise TimeoutError("Fake AI provider timed out")

        if self._should_fail:
            raise RuntimeError("Fake AI provider simulated 500 error")

        if self._next_result is not None:
            res = self._next_result
            self._next_result = None
            return res

        # Deterministic response derived from claimed category
        cat = claimed_category if claimed_category in {"pothole", "garbage"} else "other"
        sev = self.default_severity
        if cat == "garbage":
            sev = "high"

        return VisionResult(
            category=cat,
            category_confidence=self.default_confidence,
            severity=sev,
            likely_ai_generated=False,
            ai_generated_confidence=0.02,
            scene_description=f"SIMULATED (test mode): mock output for {cat}",
            model_version=self.model_version,
            prompt_version=PROMPT_VERSION,
            is_simulated=True,
        )
