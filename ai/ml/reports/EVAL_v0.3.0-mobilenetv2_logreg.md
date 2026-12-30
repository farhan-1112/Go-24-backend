# Evaluation Report — `v0.3.0-mobilenetv2_logreg` (`mobilenetv2_logreg`)

- **Dataset Hash:** `9d0eaee62a6cbfb2` | **Train/Val/Test:** `722 / 145 / 145` (clean deduped)
- **Temperature (fitted on `val`):** `1.0338` | **Val ECE (raw -> cal):** `0.0213` -> `0.0221`
- **Open-Set Rule (tuned on `val`):** reject_conf=`0.65`, min_margin=`0.0`
- **Held-Out Test:** Accuracy `0.9241`, Macro-F1 `0.9099` (95% CI `[0.8581, 0.9584]`), Test ECE `0.0449`
- **Unrelated Eval Rejection (`60` images):** `0.95`
- **ONNX Parity (`50` images):** `1.91e-06` | **Cold load:** `64.13 ms` | **Single 2-vCPU p50/p95:** `31.59/48.23 ms` | **2-Concurrent p50/p95:** `30.79/46.54 ms` | **RSS:** `327.47 MB`

## Promotion Gates
| Gate | Actual | Target | Result |
|---|---:|---|---|
| `test_macro_f1` | `0.9099` | `>= 0.9` | `PASS` |
| `recall_pothole` | `0.9589` | `>= 0.88` | `PASS` |
| `recall_garbage` | `0.8462` | `>= 0.88` | `FAIL` |
| `recall_other` | `0.913` | `>= 0.85` | `PASS` |
| `calibrated_ece` | `0.0449` | `<= 0.08` | `PASS` |
| `real_world_false_mismatch` | `NOT RUN (0 check photos supplied)` | `<= 0.03` | `FAIL` |
| `unrelated_rejection_rate` | `0.95` | `>= 0.95` | `PASS` |
| `cpu_p95_latency_ms` | `48.23` | `<= 500.0` | `PASS` |
| `rss_memory_mb` | `327.47` | `<= 500.0` | `PASS` |

## Per-Class Test Metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `pothole` | 0.9722 | 0.9589 | 0.9655 | 73 |
| `garbage` | 0.9167 | 0.8462 | 0.8800 | 26 |
| `other` | 0.8571 | 0.9130 | 0.8842 | 46 |

## Confusion Matrix (`[pothole, garbage, other]`)
```json
[[70, 0, 3], [0, 22, 4], [2, 2, 42]]
```

## Slice Metrics (`test`)
| Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `dark_luma_lt_70` | 4 | 1.0 | 1.0 |
| `dim_luma_lt_110` | 38 | 0.9211 | 0.9042 |
| `small_res_lt_600` | 25 | 0.88 | 0.8093 |
| `large_res_ge_1000` | 46 | 0.9348 | 0.925 |
| `blur_lt_200` | 12 | 1.0 | 1.0 |
| `whatsapp_recompressed_test` | 145 | 0.9103 | 0.8947 |