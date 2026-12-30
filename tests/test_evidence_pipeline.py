import io

import exifread
import pytest
from PIL import Image

from app.core.errors import (
    PayloadTooLargeException,
    UnprocessableException,
    UnsupportedMediaTypeException,
)
from app.models.evidence import BrowserLocation
from app.services.evidence_service import EvidenceService
from app.services.storage.local import LocalStorageService
from tests.image_fixtures import (
    make_corrupt_file,
    make_edited_software_jpeg,
    make_mysuru_jpeg,
    make_no_exif_jpeg,
    make_outside_mysuru_jpeg,
    make_oversized_file,
    make_renamed_txt_file,
    make_stale_timestamp_jpeg,
)


@pytest.fixture
def evidence_service(tmp_path):
    storage = LocalStorageService(base_dir=str(tmp_path))
    return EvidenceService(storage_service=storage)


@pytest.mark.asyncio
async def test_evidence_high_trust_normal_image(evidence_service):
    pin = (12.2850, 76.6350)
    photo_bytes = make_mysuru_jpeg()
    browser_loc = BrowserLocation(lat=12.2850, lng=76.6350, accuracy_m=10.0)

    item = await evidence_service.process_evidence(
        raw_bytes=photo_bytes,
        original_filename="mysuru.jpg",
        map_pin=pin,
        browser_location=browser_loc,
    )

    assert item.trust.band == "high"
    assert item.trust.score >= 70
    assert "exif_recent" in item.trust.breakdown
    assert "gps_exact" in item.trust.breakdown
    assert "browser_exact" in item.trust.breakdown
    assert "camera_present" in item.trust.breakdown

    # Verify public image has zero EXIF
    public_bytes = await evidence_service.storage.get_file(item.key_public)
    tags = exifread.process_file(io.BytesIO(public_bytes), details=False)
    assert not tags  # Zero EXIF in public copy


@pytest.mark.asyncio
async def test_evidence_no_exif_lowers_score(evidence_service):
    pin = (12.2850, 76.6350)
    photo_bytes = make_no_exif_jpeg()

    item = await evidence_service.process_evidence(
        raw_bytes=photo_bytes,
        original_filename="no_exif.jpg",
        map_pin=pin,
    )

    assert "no_exif" in item.trust.flags
    assert "no_exif" in item.trust.breakdown
    assert item.trust.breakdown["no_exif"] == -15


@pytest.mark.asyncio
async def test_evidence_outside_mysuru_flag(evidence_service):
    pin = (12.2850, 76.6350)
    # JPEG with EXIF GPS pointing to Bengaluru
    photo_bytes = make_outside_mysuru_jpeg()

    item = await evidence_service.process_evidence(
        raw_bytes=photo_bytes,
        original_filename="bengaluru.jpg",
        map_pin=pin,
    )

    assert "outside_service_area" in item.trust.flags
    assert item.trust.breakdown["exif_outside_mysuru"] == -25


@pytest.mark.asyncio
async def test_evidence_stale_timestamp_flag(evidence_service):
    pin = (12.2850, 76.6350)
    photo_bytes = make_stale_timestamp_jpeg()

    item = await evidence_service.process_evidence(
        raw_bytes=photo_bytes,
        original_filename="stale.jpg",
        map_pin=pin,
    )

    assert "exif_stale" in item.trust.flags
    assert item.trust.breakdown["exif_stale"] == -20


@pytest.mark.asyncio
async def test_evidence_editing_software_flag(evidence_service):
    pin = (12.2850, 76.6350)
    photo_bytes = make_edited_software_jpeg()

    item = await evidence_service.process_evidence(
        raw_bytes=photo_bytes,
        original_filename="photoshop.jpg",
        map_pin=pin,
    )

    assert "editing_software" in item.trust.flags
    assert item.trust.breakdown["editing_software"] == -15


@pytest.mark.asyncio
async def test_evidence_duplicate_phash_flag(evidence_service):
    pin = (12.2850, 76.6350)
    photo_bytes = make_mysuru_jpeg()

    item = await evidence_service.process_evidence(
        raw_bytes=photo_bytes,
        original_filename="dup.jpg",
        map_pin=pin,
        is_duplicate_phash=True,
    )

    assert "duplicate_image" in item.trust.flags
    assert item.trust.breakdown["duplicate_phash"] == -30


@pytest.mark.asyncio
async def test_evidence_file_rejections(evidence_service):
    pin = (12.2850, 76.6350)

    # 1. Oversized file (>10MB)
    with pytest.raises(PayloadTooLargeException):
        await evidence_service.process_evidence(
            raw_bytes=make_oversized_file(),
            original_filename="huge.jpg",
            map_pin=pin,
        )

    # 2. Text file renamed to .jpg
    with pytest.raises(UnsupportedMediaTypeException):
        await evidence_service.process_evidence(
            raw_bytes=make_renamed_txt_file(),
            original_filename="fake.jpg",
            map_pin=pin,
        )

    # 3. Corrupt file
    with pytest.raises(UnprocessableException) as exc:
        await evidence_service.process_evidence(
            raw_bytes=make_corrupt_file(),
            original_filename="corrupt.jpg",
            map_pin=pin,
        )
    assert exc.value.code == "INVALID_IMAGE"

    # 4. Tiny image (< 400px)
    tiny_img = Image.new("RGB", (300, 300), color="blue")
    buf = io.BytesIO()
    tiny_img.save(buf, format="JPEG")
    with pytest.raises(UnprocessableException) as exc:
        await evidence_service.process_evidence(
            raw_bytes=buf.getvalue(),
            original_filename="tiny.jpg",
            map_pin=pin,
        )
    assert exc.value.code == "IMAGE_TOO_SMALL"
