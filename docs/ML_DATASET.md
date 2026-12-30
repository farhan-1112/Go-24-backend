# Go-24 ML Dataset Documentation

Detailed audit findings live in `ml/reports/dataset_audit.md`. This document summarizes the raw inventory, licence status, preprocessing contract, and what data is still required before promoting a production model.

## Raw Inventory (`Go-24 dataset/`, audited 2026-12-07)

- **Raw files:** `812` images (`train`: `649`, `validation`: `163`) across 4 folders:
  - `road crack`: `222` (`177` train, `45` val)
  - `garbage dump`: `200` (`160` train, `40` val)
  - `broken road`: `195` (`156` train, `39` val)
  - `pothole`: `195` (`156` train, `39` val)
- **Container formats & modes:** `743` JPEG, `54` PNG, `15` WEBP disguised with `.jpg`/`.png` extensions; RGB (`777`), RGBA (`20`), Palette (`9`), L (`5`), CMYK (`1`).
- **Labels present:** Category folder names only. Zero severity labels, zero bounding boxes, zero segmentation masks, and **`0` images in the `other` class**.

## Deduplication & Clean Splits

- **Original validation leakage:** `21 / 163` (`12.88%`) of the raw `validation/` folder matched `train/` identically by SHA-256 (`14`) or near-duplicate `phash <= 6` (`7`), including cross-class identical conflicts (`broken road/000001.jpg` == `road crack/000029.jpg`, `road crack/000248.jpg` == `validation/broken road/000132.jpg`).
- **Deduplicated clean split (`ml/data/splits/splits_meta.json`, seed `42`):**
  - Dropped `< 400px` shortest side: `59` (including `1x1` pixel `train/broken road/000068.png`).
  - Dropped exact SHA-256 duplicates: `39`.
  - Remaining unique images: `695` clustered into `682` `phash <= 6` groups.
  - Stratified Group Split (`train / val / test`):
    - `train`: `496` (`366` pothole, `130` garbage)
    - `val`: `100` (`74` pothole, `26` garbage)
    - `test`: `99` (`73` pothole, `26` garbage)
    - `real_world_check`: `0` (awaiting user-supplied Mysuru phone photos)
    - `unrelated_eval`: `0` (awaiting user-supplied / permissively licensed negative set)

## Licence & Provenance Findings

- **CRITICAL:** `Go-24 dataset/` contains no licence or attribution file and shows automated image-search scraping patterns (`153` EXIF-tagged `Dreamstime.com`, `4` `Science Photo Library`, `1` `Alamy`, `1` `Shutterstock`, watermarked stock photos, book/album/video-game covers, and `25-35%` unrelated noise in `broken road`).
- These assets are **strictly excluded from git and redistribution** and should only be used for offline prototyping until replaced by:
  1. Permissively licensed open datasets (CC0 / CC-BY 4.0 / Apache-2.0 / MIT — verify every dataset before importing; avoid AGPL/Ultralytics dependencies), and/or
  2. Real Mysuru citizen-style phone captures and officer-verified complaints covered by an approved privacy notice (`ml/data/export_feedback.py`).

## Preprocessing Contract (`manifest.json`)

Training (`ml/utils/preprocessing.py`) and backend production serving (`backend/app/services/ai/local_provider.py`) share the identical preprocessing steps:
1. Optional EXIF transpose (`ImageOps.exif_transpose`) & `.convert("RGB")`.
2. Short-side resize to `256` px (`Image.Resampling.BILINEAR`).
3. Center crop to `224 x 224`.
4. Float32 scale `[0, 1]`, normalize with `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`, NCHW `(1, 3, 224, 224)`.

## Next Data Needed Before Production Promotion

1. **`other` class (~250+ clean images):** selfies, food, documents, screenshots, indoor scenes, clean Mysuru roads/streets, speed bumps, manholes, shadows, puddles, leaves, empty bins, construction debris.
2. **Real-world Mysuru check set (~50–100+ photos):** authentic phone camera captures of Mysuru potholes, ward garbage dumps, and everyday non-complaint scenes (never trained on; used exclusively for `real_world_false_mismatch <= 0.03`).
3. **Improved Mysuru garbage coverage:** current raw `garbage dump` relies heavily on Western industrial landfills (~50%+), yielding low test recall (`0.8077`) and misclassifications against potholes; collect local street waste & bin overflows.
4. **Severity labels (optional Phase 2):** only revisit after collecting >= 150 reliably graded `low` / `medium` / `high` photos per class.
