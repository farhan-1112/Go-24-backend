"""Comprehensive tests for LocalVisionProvider, ONNX safety checks, preprocessing parity,
/readyz readiness reporting, officer AI feedback persistence & audit trail, and citizen redaction.
"""

import asyncio
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from PIL import Image

from app.core.config import settings
from app.db.seed import seed_database
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.complaint_repository import ComplaintRepository
from app.services.ai.base import AISkippedError
from app.services.ai.factory import clear_local_provider_cache, get_ai_provider
from app.services.ai.gemini_provider import GeminiAIProvider
from app.services.ai.local_provider import LocalVisionProvider, preprocess_image_bytes
from app.services.ai_pipeline_service import AIPipelineService
from app.services.storage.local import LocalStorageService


# ---------------------------------------------------------------------------
# Inline minimal ONNX builder for test fixtures (zero dependency on `ml/`)
# ---------------------------------------------------------------------------
def _varint(val: int) -> bytes:
    if val < 0:
        val &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _f_varint(no: int, val: int) -> bytes:
    return _varint((no << 3) | 0) + _varint(val)


def _f_bytes(no: int, payload: bytes) -> bytes:
    return _varint((no << 3) | 2) + _varint(len(payload)) + payload


def _f_str(no: int, text: str) -> bytes:
    return _f_bytes(no, text.encode("utf-8"))


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
    chunks = [_f_varint(1, int(d)) for d in arr_c.shape]
    chunks.extend([_f_varint(2, 1), _f_str(8, name), _f_bytes(9, arr_c.tobytes())])
    return b"".join(chunks)


def _value_info(name: str, dims: Sequence[int | None]) -> bytes:
    dim_msgs = []
    for d in dims:
        if d is None:
            dim_msgs.append(_f_bytes(1, _f_str(2, "batch")))
        else:
            dim_msgs.append(_f_bytes(1, _f_varint(1, int(d))))
    tensor_type = _f_varint(1, 1) + _f_bytes(2, b"".join(dim_msgs))
    return _f_str(1, name) + _f_bytes(2, _f_bytes(1, tensor_type))


def _attr_int(name: str, val: int) -> bytes:
    return _f_str(1, name) + _f_varint(3, int(val)) + _f_varint(20, 2)


def _node(op_type: str, inputs: Sequence[str], outputs: Sequence[str], attrs=()) -> bytes:
    parts = [_f_str(1, i) for i in inputs] + [_f_str(2, o) for o in outputs] + [_f_str(4, op_type)]
    parts.extend(_f_bytes(5, a) for a in attrs)
    return b"".join(parts)


def build_dummy_gap_onnx(weights: np.ndarray, bias: np.ndarray, size: int = 224) -> bytes:
    """Builds a minimal valid ONNX opset-17 classifier `(N,3,H,W) -> logits(N,C)`."""
    n_classes, in_ch = weights.shape
    nodes = [
        _node("GlobalAveragePool", ["input"], ["pooled"]),
        _node("Flatten", ["pooled"], ["flat"], attrs=[_attr_int("axis", 1)]),
        _node("Gemm", ["flat", "fc_w", "fc_b"], ["logits"], attrs=[_attr_int("transB", 1)]),
    ]
    inits = [("fc_w", weights.astype(np.float32)), ("fc_b", bias.astype(np.float32))]
    graph = b"".join([
        *(_f_bytes(1, n) for n in nodes),
        _f_str(2, "dummy_test"),
        *(_f_bytes(5, _tensor_proto(k, v)) for k, v in inits),
        _f_bytes(11, _value_info("input", [None, in_ch, size, size])),
        _f_bytes(12, _value_info("logits", [None, n_classes])),
    ])
    return b"".join([
        _f_varint(1, 9),
        _f_str(2, "go24-test"),
        _f_str(3, "1.0"),
        _f_bytes(7, graph),
        _f_bytes(8, _f_varint(2, 17)),
    ])


def write_onnx_fixture(
    model_dir: Path,
    weights: np.ndarray,
    bias: np.ndarray,
    *,
    labels=None,
    version: str = "test-onnx-v1",
    temperature: float = 1.0,
    mismatch_threshold: float = 0.7,
    open_set_reject_confidence: float = 0.0,
    tamper_hash: bool = False,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx_bytes = build_dummy_gap_onnx(weights, bias)
    onnx_path = model_dir / "model.onnx"
    onnx_path.write_bytes(onnx_bytes)

    digest = hashlib.sha256(onnx_bytes).hexdigest()
    if tamper_hash:
        digest = "0" * 64

    manifest = {
        "version": version,
        "onnx_filename": "model.onnx",
        "onnx_sha256": digest,
        "labels": labels or ["pothole", "garbage", "other"],
        "temperature": temperature,
        "dataset_sha256": "deadbeef1234",
        "preprocessing": {
            "resize_short_side": 256,
            "crop_size": 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "thresholds": {
            "mismatch_confidence": mismatch_threshold,
            "open_set_reject_confidence": open_set_reject_confidence,
        },
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return model_dir


def make_jpeg_bytes(color=(120, 80, 40), size=(320, 240)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


async def _seed_complaint(
    mock_mongo,
    storage: LocalStorageService,
    tracking_id: str,
    *,
    claimed_category: str = "pothole",
    department_code: str = "PWD",
    policy_version: str | None = "1.1",
) -> dict:
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)

    cit_repo = CitizenRepository(auth_db)
    citizen = await cit_repo.create_citizen(
        full_name="Private Citizen Name",
        email=f"private.{tracking_id.lower()}@example.com",
        password_hash="hashedpw",
        address="Secret House Address 42, Mysuru",
        pincode="570023",
        language="en",
    )

    pub_key = await storage.save_file(make_jpeg_bytes(), "public", ext="jpg")
    orig_key = await storage.save_file(make_jpeg_bytes(), "private", ext="jpg")
    now = datetime.now(timezone.utc)
    doc = {
        "tracking_id": tracking_id,
        "citizen_id": str(citizen["_id"]),
        "category": claimed_category,
        "department_code": department_code,
        "description": "Large hazard near junction",
        "location": {"type": "Point", "coordinates": [76.64, 12.31]},
        "locality": "Vijayanagar",
        "pincode": "570023",
        "status": "submitted",
        "severity": "pending",
        "severity_rank": 0,
        "category_mismatch": False,
        "privacy_policy_version": policy_version,
        "evidence": [
            {
                "key_original": orig_key,
                "key_public": pub_key,
                "sha256": f"sha_{tracking_id}",
                "phash": "abcd1234abcd1234",
                "mime": "image/jpeg",
                "size_bytes": 1000,
                "trust": {
                    "score": 80,
                    "band": "high",
                    "flags": [],
                    "breakdown": {"base": 50, "exif_present": 10, "live_capture_bonus": 20},
                },
            }
        ],
        "status_history": [],
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }
    return await ComplaintRepository(complaints_db).create_complaint(doc)


@pytest.fixture(autouse=True)
def _reset_local_cache():
    clear_local_provider_cache()
    yield
    clear_local_provider_cache()


# ---------------------------------------------------------------------------
# 1. LocalVisionProvider + Preprocessing Parity + Safety Gates
# ---------------------------------------------------------------------------
def test_preprocessing_parity_against_reference():
    """Verifies local_provider preprocessing matches the reference transform on non-square images."""
    raw = np.zeros((240, 320, 3), dtype=np.uint8)
    raw[:, :160, 0] = 220
    raw[120:, :, 1] = 180
    raw[:, 160:, 2] = 90
    buf = io.BytesIO()
    Image.fromarray(raw, mode="RGB").save(buf, format="JPEG", quality=72)  # WhatsApp-like JPEG pass
    jpeg_bytes = buf.getvalue()

    spec = {
        "resize_short_side": 256,
        "crop_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    got = preprocess_image_bytes(jpeg_bytes, spec)

    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        im = im.convert("RGB")
        w, h = im.size
        new_h = 256
        new_w = int(round(w * (256 / h)))
        resized = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (resized.width - 224) // 2
        top = (resized.height - 224) // 2
        cropped = resized.crop((left, top, left + 224, top + 224))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        expected = np.transpose((arr - mean) / std, (2, 0, 1))[None, ...].astype(np.float32)

    assert got.shape == (1, 3, 224, 224)
    assert np.allclose(got, expected, atol=1e-6)


@pytest.mark.asyncio
async def test_local_provider_loads_predicts_and_keeps_severity_pending(tmp_path):
    # Bias index 1 (`garbage`) strongly high so prediction is deterministically garbage
    weights = np.zeros((3, 3), dtype=np.float32)
    bias = np.array([-2.0, 4.0, -1.0], dtype=np.float32)
    mdir = write_onnx_fixture(tmp_path / "m1", weights, bias)

    provider = LocalVisionProvider(model_dir=str(mdir))
    assert provider.is_loaded is True
    assert provider.model_version == "test-onnx-v1"

    result = await provider.analyse(make_jpeg_bytes(), claimed_category="pothole")
    assert result.category == "garbage"
    assert result.category_confidence > 0.95
    assert len(result.top_predictions) == 2
    assert result.top_predictions[0]["category"] == "garbage"
    assert result.severity == "pending"
    assert result.likely_ai_generated is None
    assert result.scene_description is None
    assert result.dataset_hash == "deadbeef1234"


@pytest.mark.asyncio
async def test_missing_and_corrupt_or_tampered_models_degrade_to_skipped(tmp_path, mock_mongo):
    storage = LocalStorageService(str(tmp_path / "storage"))
    c1 = await _seed_complaint(mock_mongo, storage, "GO24-MYS-MISS01")

    # Case A: missing model directory -> AISkippedError -> complaint status "skipped"
    missing_provider = LocalVisionProvider(model_dir=str(tmp_path / "nonexistent"))
    assert missing_provider.is_loaded is False
    assert missing_provider.load_error == "local_model_missing"
    with pytest.raises(AISkippedError):
        await missing_provider.analyse(make_jpeg_bytes(), "pothole")

    pipe = AIPipelineService(storage_service=storage, ai_provider=missing_provider)
    res1 = await pipe.run_ai_analysis_task(c1["tracking_id"])
    assert res1["evidence"][0]["ai"]["status"] == "skipped"
    assert res1["severity"] == "pending"

    # Case B: tampered ONNX file vs SHA-256 -> refused load
    weights = np.zeros((3, 3), dtype=np.float32)
    bias = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tampered_dir = write_onnx_fixture(tmp_path / "tampered", weights, bias, tamper_hash=True)
    tampered_provider = LocalVisionProvider(model_dir=str(tampered_dir))
    assert tampered_provider.is_loaded is False
    assert tampered_provider.load_error == "local_model_hash_mismatch"

    # Case C: corrupt ONNX bytes matching corrupt hash -> refused cleanly by ORT without crashing
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    bad_bytes = b"not a valid onnx protobuf"
    (corrupt_dir / "model.onnx").write_bytes(bad_bytes)
    (corrupt_dir / "manifest.json").write_text(
        json.dumps({
            "version": "bad",
            "onnx_filename": "model.onnx",
            "onnx_sha256": hashlib.sha256(bad_bytes).hexdigest(),
            "labels": ["pothole", "garbage", "other"],
        }),
        encoding="utf-8",
    )
    corrupt_provider = LocalVisionProvider(model_dir=str(corrupt_dir))
    assert corrupt_provider.is_loaded is False
    assert corrupt_provider.load_error.startswith("local_model_load_failed:")


@pytest.mark.asyncio
async def test_invalid_output_shape_timeout_and_queue_limit(tmp_path, mock_mongo):
    # Invalid output shape (manifest lists 3 labels, ONNX outputs 5 logits)
    mdir = write_onnx_fixture(
        tmp_path / "badshape",
        np.zeros((5, 3), dtype=np.float32),
        np.zeros((5,), dtype=np.float32),
        labels=["pothole", "garbage", "other"],
    )
    bad_shape_provider = LocalVisionProvider(model_dir=str(mdir))
    storage = LocalStorageService(str(tmp_path / "storage"))
    c1 = await _seed_complaint(mock_mongo, storage, "GO24-MYS-BADSHP")
    pipe = AIPipelineService(storage_service=storage, ai_provider=bad_shape_provider)
    res_shape = await pipe.run_ai_analysis_task(c1["tracking_id"])
    assert res_shape["evidence"][0]["ai"]["status"] == "failed"
    assert "Invalid ONNX output shape" in res_shape["evidence"][0]["ai"]["error"]

    # Queue saturation and timeout
    good_dir = write_onnx_fixture(
        tmp_path / "goodq",
        np.zeros((3, 3), dtype=np.float32),
        np.array([2.0, 0.0, 0.0], dtype=np.float32),
    )
    q_provider = LocalVisionProvider(
        model_dir=str(good_dir), max_concurrency=1, max_queue=1, timeout_seconds=1
    )

    def _slow_infer(_bytes):
        time.sleep(1.4)
        return np.array([[2.0, 0.0, 0.0]], dtype=np.float32), 1400.0

    q_provider._run_sync_inference = _slow_infer  # type: ignore[method-assign]
    first_task = asyncio.create_task(q_provider.analyse(make_jpeg_bytes(), "pothole"))
    await asyncio.sleep(0.05)  # first_task now occupies max_queue=1

    with pytest.raises(AISkippedError) as skip_info:
        await q_provider.analyse(make_jpeg_bytes(), "pothole")
    assert skip_info.value.reason == "local_queue_full"

    with pytest.raises(asyncio.TimeoutError):
        await first_task


@pytest.mark.asyncio
async def test_mismatch_threshold_and_concurrent_updates(tmp_path, mock_mongo, monkeypatch):
    # Bias produces ~0.78 probability on garbage vs 0.22 on pothole+other
    weights = np.zeros((3, 3), dtype=np.float32)
    bias = np.array([0.0, 1.8, -1.0], dtype=np.float32)
    mdir = write_onnx_fixture(tmp_path / "thresh", weights, bias, mismatch_threshold=0.88)
    provider = LocalVisionProvider(model_dir=str(mdir))
    storage = LocalStorageService(str(tmp_path / "storage"))

    monkeypatch.setattr(settings, "AI_CATEGORY_MISMATCH_THRESHOLD", None)
    c1 = await _seed_complaint(mock_mongo, storage, "GO24-MYS-THR01", claimed_category="pothole")
    pipe = AIPipelineService(storage_service=storage, ai_provider=provider)
    r1 = await pipe.run_ai_analysis_task(c1["tracking_id"])
    # Confidence ~0.81 < manifest threshold 0.88 -> no mismatch flag
    assert r1["category_mismatch"] is False

    # Override via settings lowers threshold to 0.70 -> same prediction now flags mismatch
    monkeypatch.setattr(settings, "AI_CATEGORY_MISMATCH_THRESHOLD", 0.70)
    c2 = await _seed_complaint(mock_mongo, storage, "GO24-MYS-THR02", claimed_category="pothole")
    r2 = await pipe.run_ai_analysis_task(c2["tracking_id"])
    assert r2["category_mismatch"] is True

    # Concurrent update race safety
    c3 = await _seed_complaint(mock_mongo, storage, "GO24-MYS-RACE1", claimed_category="pothole")
    res_a, res_b = await asyncio.gather(
        pipe.run_ai_analysis_task(c3["tracking_id"]),
        pipe.run_ai_analysis_task(c3["tracking_id"]),
    )
    assert res_a is not None and res_b is not None
    final_doc = await ComplaintRepository().get_by_tracking_id_unscoped(c3["tracking_id"])
    assert final_doc["evidence"][0]["ai"]["status"] == "completed"


@pytest.mark.asyncio
async def test_daily_limit_only_blocks_gemini_and_gemini_still_works(tmp_path, mock_mongo, monkeypatch):
    weights = np.zeros((3, 3), dtype=np.float32)
    bias = np.array([3.0, 0.0, 0.0], dtype=np.float32)
    mdir = write_onnx_fixture(tmp_path / "localok", weights, bias)
    local_p = LocalVisionProvider(model_dir=str(mdir))
    storage = LocalStorageService(str(tmp_path / "storage"))

    # Exhaust daily external API quota
    monkeypatch.setattr(settings, "AI_DAILY_CALL_LIMIT", 0)
    c_local = await _seed_complaint(mock_mongo, storage, "GO24-MYS-LOCOK")
    local_res = await AIPipelineService(storage_service=storage, ai_provider=local_p).run_ai_analysis_task(
        c_local["tracking_id"]
    )
    assert local_res["evidence"][0]["ai"]["status"] == "completed"

    c_gem = await _seed_complaint(mock_mongo, storage, "GO24-MYS-GEMLIM")
    gem_p = GeminiAIProvider(api_key="dummy-key", model="gemini-2.5-flash")
    gem_res = await AIPipelineService(storage_service=storage, ai_provider=gem_p).run_ai_analysis_task(
        c_gem["tracking_id"]
    )
    assert gem_res["evidence"][0]["ai"]["status"] == "skipped"
    assert gem_res["evidence"][0]["ai"]["error"] == "daily_call_limit_exceeded"

    monkeypatch.setattr(settings, "AI_ENABLED", True)
    monkeypatch.setattr(settings, "AI_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "dummy-key")
    assert isinstance(get_ai_provider(), GeminiAIProvider)

    # Mocked Gemini HTTP response still parses VisionResult cleanly
    import httpx

    async def _mock_post(self, url, **kwargs):
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps({
                                        "category": "pothole",
                                        "category_confidence": 0.94,
                                        "severity": "high",
                                        "likely_ai_generated": False,
                                        "ai_generated_confidence": 0.02,
                                        "scene_description": "Deep crater on asphalt",
                                    })
                                }
                            ]
                        }
                    }
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _mock_post)
    monkeypatch.setattr(settings, "AI_DAILY_CALL_LIMIT", 500)
    parsed = await gem_p.analyse(make_jpeg_bytes(), "pothole")
    assert parsed.category == "pothole"
    assert parsed.severity == "high"
    assert parsed.scene_description == "Deep crater on asphalt"


# ---------------------------------------------------------------------------
# 2. /readyz + Officer Feedback API + Citizen Redaction
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_readyz_never_exposes_filesystem_paths(client, tmp_path, monkeypatch):
    mdir = write_onnx_fixture(
        tmp_path / "secret_fs_folder" / "v1",
        np.zeros((3, 3), dtype=np.float32),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        version="v0.9.9-test",
    )
    monkeypatch.setattr(settings, "AI_ENABLED", True)
    monkeypatch.setattr(settings, "AI_PROVIDER", "local")
    monkeypatch.setattr(settings, "AI_MODEL_DIR", str(mdir))

    for route in ("/readyz", "/api/v1/readyz"):
        resp = await client.get(route)
        assert resp.status_code == 200
        body = resp.json()
        assert body["ai"] == {
            "provider": "local",
            "model_loaded": True,
            "model_version": "v0.9.9-test",
            "is_pilot": False,
        }
        raw_text = json.dumps(body)
        assert "secret_fs_folder" not in raw_text
        assert ".onnx" not in raw_text
        assert "manifest.json" not in raw_text


@pytest.mark.asyncio
async def test_officer_ai_feedback_and_citizen_redaction(client, tmp_path, mock_mongo, monkeypatch):
    storage = LocalStorageService(str(tmp_path / "storage"))
    c = await _seed_complaint(
        mock_mongo,
        storage,
        "GO24-MYS-FDBK1",
        claimed_category="pothole",
        department_code="ROADS",
        policy_version="1.1",
    )
    tracking_id = c["tracking_id"]

    # Populate completed AI block on the complaint
    await ComplaintRepository(mock_mongo[settings.MONGO_DB_COMPLAINTS]).update_ai_analysis_result(
        tracking_id=tracking_id,
        ai_block={
            "status": "completed",
            "model_version": "v0.1.0-local",
            "category": "garbage",
            "category_confidence": 0.91,
            "top_predictions": [
                {"category": "garbage", "confidence": 0.91},
                {"category": "pothole", "confidence": 0.07},
            ],
            "severity": "pending",
            "dataset_hash": "hash123",
            "scene_description": None,
            "likely_ai_generated": None,
        },
        severity="pending",
        severity_rank=0,
        category_mismatch=True,
    )

    # Authenticate officer, wrong-dept officer, and citizen
    pwd_res = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": settings.ROADS_OFFICER_PASSWORD},
    )
    swm_res = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.SANITATION_OFFICER_EMAIL, "password": settings.SANITATION_OFFICER_PASSWORD},
    )
    pwd_headers = {"Authorization": f"Bearer {pwd_res.json()['access_token']}"}
    swm_headers = {"Authorization": f"Bearer {swm_res.json()['access_token']}"}

    # Generate valid citizen access token directly for citizen redaction & RBAC checks
    from app.core.security import create_access_token

    citizen_token = create_access_token(subject=str(c["citizen_id"]), role="citizen")
    cit_headers = {"Authorization": f"Bearer {citizen_token}"}

    # 1. Citizen cannot access feedback endpoint (403) and citizen APIs never leak AI/trust
    r_cit_post = await client.post(
        f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
        json={"is_correct": True},
        headers=cit_headers,
    )
    assert r_cit_post.status_code == 403

    r_cit_detail = await client.get(f"/api/v1/complaints/{tracking_id}", headers=cit_headers)
    assert r_cit_detail.status_code == 200
    detail_str = json.dumps(r_cit_detail.json())
    assert "category_mismatch" not in detail_str
    assert "trust_score" not in detail_str
    assert '"ai"' not in detail_str

    # 2. Wrong-department officer gets 404
    r_wrong = await client.post(
        f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
        json={"is_correct": True},
        headers=swm_headers,
    )
    assert r_wrong.status_code == 404

    # 3. Validation failures: No without corrected_category -> 422; extra field -> 422
    r_missing_cat = await client.post(
        f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
        json={"is_correct": False},
        headers=pwd_headers,
    )
    assert r_missing_cat.status_code == 422

    r_extra = await client.post(
        f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
        json={"is_correct": True, "unexpected": "bad"},
        headers=pwd_headers,
    )
    assert r_extra.status_code == 422

    # 4. Submit Yes -> then update to No + pothole (idempotent upsert)
    r_yes = await client.post(
        f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
        json={"is_correct": True},
        headers=pwd_headers,
    )
    assert r_yes.status_code == 200
    assert r_yes.json()["corrected_category"] == "garbage"

    r_no = await client.post(
        f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
        json={"is_correct": False, "corrected_category": "pothole", "corrected_severity": "high"},
        headers=pwd_headers,
    )
    assert r_no.status_code == 200
    assert r_no.json()["is_correct"] is False
    assert r_no.json()["corrected_category"] == "pothole"

    # Single doc persisted with zero citizen PII
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    fb_docs = await complaints_db.ai_feedback.find({}).to_list(length=10)
    assert len(fb_docs) == 1
    for forbidden_key in ("citizen_id", "email", "name", "full_name", "address", "ip_address"):
        assert forbidden_key not in fb_docs[0]
    assert fb_docs[0]["privacy_policy_version"] == "1.1"

    # Audit log recorded (AuditRepository uppercases action string)
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    audit = await auth_db.audit_logs.find_one({"action": "OFFICER.AI_FEEDBACK_SUBMITTED"})
    assert audit is not None
    assert audit["target_id"] == tracking_id

    # Officer complaint detail includes saved ai_feedback
    r_det = await client.get(f"/api/v1/officer/complaints/{tracking_id}", headers=pwd_headers)
    assert r_det.status_code == 200
    det_json = r_det.json()
    assert det_json["ai_feedback"]["corrected_category"] == "pothole"
    assert det_json["ai_feedback"]["is_correct"] is False

    # 5. Rate limiter enforces cap on rapid feedback spam
    from app.routers import officer as officer_router

    officer_router.ai_feedback_rate_limiter.reset()
    monkeypatch.setattr(officer_router.ai_feedback_rate_limiter, "max_requests", 2)
    assert (
        await client.post(
            f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
            json={"is_correct": True},
            headers=pwd_headers,
        )
    ).status_code == 200
    assert (
        await client.post(
            f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
            json={"is_correct": True},
            headers=pwd_headers,
        )
    ).status_code == 200
    r_limited = await client.post(
        f"/api/v1/officer/complaints/{tracking_id}/ai-feedback",
        json={"is_correct": True},
        headers=pwd_headers,
    )
    assert r_limited.status_code == 429
    officer_router.ai_feedback_rate_limiter.reset()
