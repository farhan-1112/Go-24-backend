import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.data.augmentations import apply_citizen_phone_augmentations  # noqa: E402
from ml.data.build_splits import (  # noqa: E402
    assert_zero_leakage,
    assign_group_splits,
    deduplicate_and_group,
)
from ml.utils.preprocessing import preprocess_pil_to_tensor, simulate_backend_jpeg  # noqa: E402


def _rec(idx: int, label: str, sha: str, phash: str, min_dim: int = 600):
    return {
        "rel_path": f"fake/{label}/{idx}.jpg",
        "label": label,
        "sha256": sha,
        "phash": phash,
        "min_dim": min_dim,
    }


def test_dedup_grouping_and_zero_leakage_splits():
    records = []
    # Build 30 distinct phashes + duplicate copies across both exact sha and identical phash
    for i in range(30):
        lbl = ["pothole", "garbage", "other"][i % 3]
        ph = f"{(i + 1) * 0x0F0F0F0F0F0F0F0F % (1 << 64):016x}"
        records.append(_rec(i, lbl, f"sha_{i}", ph))
    # Add exact SHA duplicate and near-duplicate phash (1 bit diff) of item 0
    records.append(_rec(99, "pothole", "sha_0", records[0]["phash"]))
    ph0_near = f"{(int(records[0]['phash'], 16) ^ 1):016x}"
    records.append(_rec(100, "pothole", "sha_near_0", ph0_near))
    # Tiny image (< 400px) should be excluded
    records.append(_rec(101, "pothole", "sha_tiny", "0000000000000000", min_dim=200))

    cleaned, stats = deduplicate_and_group(records, min_short_side_px=400, phash_threshold=6)
    assert stats["dropped_below_min_dim"] == 1
    assert stats["exact_sha_dropped"] == 1

    # Reproducible seeded splits
    s1 = assign_group_splits(cleaned, seed=42)
    s2 = assign_group_splits(cleaned, seed=42)
    assert [r["sha256"] for r in s1["train"]] == [r["sha256"] for r in s2["train"]]
    assert [r["sha256"] for r in s1["val"]] == [r["sha256"] for r in s2["val"]]
    assert [r["sha256"] for r in s1["test"]] == [r["sha256"] for r in s2["test"]]
    assert_zero_leakage(s1, phash_threshold=6)

    # Deliberately introduce leak -> assert_zero_leakage must fail
    s_bad = {"train": list(s1["train"]), "val": list(s1["val"]) + [s1["train"][0]], "test": list(s1["test"])}
    with pytest.raises(AssertionError):
        assert_zero_leakage(s_bad, phash_threshold=6)


def test_augmentations_and_preprocessing_parity():
    img = Image.new("RGB", (640, 480), color=(90, 120, 140))
    sanitized = simulate_backend_jpeg(img, max_side=1600, quality=80)
    assert sanitized.mode == "RGB"

    aug = apply_citizen_phone_augmentations(sanitized, random.Random(42))
    assert aug.mode == "RGB"

    t1 = preprocess_pil_to_tensor(sanitized)
    t2 = preprocess_pil_to_tensor(sanitized)
    assert t1.shape == (1, 3, 224, 224)
    assert t1.dtype == np.float32
    assert np.allclose(t1, t2)
