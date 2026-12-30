# Go-24 Model Card — Civic Photo Category Classifier

> [!WARNING]
> **Promotion Status: NOT PROMOTED (`backend/models/current/` intentionally empty).**
> Candidate models exported so far (`v0.1.0-multiscale_logreg`, `v0.1.0-multiscale_mlp`) failed one or more promotion gates (`ml/promote.py` refused exit code `1`). The backend safely degrades to `AI status = "skipped"` until a model passes every gate and is promoted.

## Intended Use & Scope

- **Task:** 3-class civic photo triage (`pothole`, `garbage`, `other`) supporting Mysuru City Corporation (MCC) complaint routing.
- **Advisory Only:** Model predictions and category mismatch flags (`category_mismatch`) assist officers inside the Officer Portal and **never block or fail** citizen complaint submissions and **never determine complaint validity automatically**.
- **Out of Scope:**
  - **Severity classification:** Disabled (`severity` remains `"pending"` for field officers; 0 severity training labels exist).
  - **Synthetic / AI-generated media detection:** Disabled (`likely_ai_generated` reported as `None`/unknown; small vision classifiers do not generalize reliably to new generators — integrity signals rely on EXIF, SHA-256, and perceptual hash checks).
  - **Protected attributes:** Must never be used to infer demographics or identity.

## Training Data & Licences

- **Source audited:** `Go-24 dataset/` (`812` raw images -> `695` deduplicated unique images across `496` train / `100` val / `99` held-out test, dataset SHA-256 prefix `75280be2aa1f0484`).
- **Licence status:** Contains unattributed stock agency scrapes (`153+` Dreamstime/Alamy/Shutterstock/SPL hits) and non-civic noise; **candidate weights must not be redistributed or deployed to production** without dataset replacement (CC-BY/CC0/original captures).
- **Serving Runtime Stack (Permissive):** `onnxruntime` (MIT), `numpy` (BSD-3), `Pillow` (HPND), FastAPI/Pydantic (MIT). Zero GPL/AGPL dependencies (no Ultralytics) and zero PyTorch in the production backend image.

## Latest Candidate Evaluation Metrics (`v0.1.0-multiscale_mlp`)

Evaluated on the deduplicated held-out `test` split (`99` images) from `ml/reports/EVAL_v0.1.0-multiscale_mlp.md`:

| Metric / Gate | Actual | Target | Result |
|---|---:|---|---|
| Held-out Test Accuracy | `0.9293` | — | Info |
| Test Macro-F1 | `0.9051` | `>= 0.90` | PASS |
| Pothole Recall | `0.9726` (`71/73`) | `>= 0.88` | PASS |
| Garbage Recall | `0.8077` (`21/26`) | `>= 0.88` | **FAIL** |
| Calibrated Test ECE (`T = 2.2448`) | `0.0518` | `<= 0.08` | PASS |
| `other` Class Support | `0` images | Present | **MISSING** |
| Real-world False Mismatch | Not Run (`0` Mysuru photos) | `<= 0.03` | **FAIL** |
| Unrelated Image Rejection Rate | Not Run (`0` eval photos) | `>= 0.95` | **FAIL** |
| ONNX CPU Benchmark (`20` concurrent `1600x1200` JPEGs, `max_concurrency=2`) | p50 `145.13 ms`, p95 `247.41 ms` | `<= 500 ms` | PASS |
| Process RSS Memory (`20` concurrent requests) | `121.90 MB` (`165.10 MB` peak) | `<= 500 MB` | PASS |

*(Note: Single-batch sequential eval script reported `cpu_p95_latency_ms = 691.84 ms` cold tail with `0.0 MB` due to a Windows `GetProcessMemoryInfo` handle-typing bug now fixed in `ml/train_cpu_native.py`.)*

### Test Slice Breakdown (`v0.1.0-multiscale_mlp`)

| Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `dim_luma_lt_110` (low light / overcast) | `33` | `0.9091` | `0.8563` |
| `large_res_ge_1000` | `40` | `0.8750` | `0.8545` |
| `small_res_lt_600` | `19` | `1.0000` | `1.0000` |
| `whatsapp_recompressed_test` | `99` | `0.9394` | `0.9175` |
| `blur_lt_200` | `0` | N/A | N/A |

*(Compare `v0.1.0-multiscale_logreg`: Test Accuracy `0.9091`, Macro-F1 `0.8841`, Pothole Recall `0.9315`, Garbage Recall `0.8462`, Test ECE `0.0431`, single-batch p95 `97.79 ms`.)*

## Known Weaknesses & Failure Modes

1. **Zero `other` training examples:** Model cannot yet reliably reject unrelated uploads (selfies, documents, speed bumps, clean roads) without open-set confidence thresholding tested on negative examples.
2. **Garbage under-recall (`80.77%`):** Wet/dark garbage scenes are frequently confused with dark pavement potholes (`5 / 26` test garbage images mispredicted as `pothole`).
3. **Geographic & Camera Domain Gap:** Stock western potholes and industrial landfills differ markedly from urban Indian street conditions in Mysuru.
4. **Motion Blur Untested:** Zero images in `blur_lt_200` exist in the current test split.

## Release Record Template (Copy for Future Promoted Models)

```yaml
model_version: "vX.Y.Z"
dataset_sha256: "<hash>"
onnx_sha256: "<sha256>"
promoted_at: "<ISO-8601 UTC>"
architecture: "<e.g., mobilenet_v3_large>"
gates_passed: true
notes: "<slice observations and training improvements>"
```
