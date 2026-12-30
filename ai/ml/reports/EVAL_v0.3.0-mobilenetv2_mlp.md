# Evaluation Report — `v0.3.0-mobilenetv2_mlp` (`mobilenetv2_mlp`)

- **Dataset Hash:** `9d0eaee62a6cbfb2` | **Train/Val/Test:** `722 / 145 / 145` (clean deduped)
- **Temperature (fitted on `val`):** `1.3137` | **Val ECE (raw -> cal):** `0.0179` -> `0.0484`
- **Open-Set Rule (tuned on `val`):** reject_conf=`0.0`, min_margin=`0.0`
- **Held-Out Test:** Accuracy `0.931`, Macro-F1 `0.916` (95% CI `[0.8576, 0.963]`), Test ECE `0.0357`
- **Unrelated Eval Rejection (`60` images):** `0.7833`
- **ONNX Parity (`50` images):** `2.86e-06` | **Cold load:** `74.48 ms` | **Single 2-vCPU p50/p95:** `28.05/47.29 ms` | **2-Concurrent p50/p95:** `25.11/39.88 ms` | **RSS:** `343.23 MB`

## Promotion Gates
| Gate | Actual | Target | Result |
|---|---:|---|---|
| `test_macro_f1` | `0.916` | `>= 0.9` | `PASS` |
| `recall_pothole` | `0.9589` | `>= 0.88` | `PASS` |
| `recall_garbage` | `0.8462` | `>= 0.88` | `FAIL` |
| `recall_other` | `0.9348` | `>= 0.85` | `PASS` |
| `calibrated_ece` | `0.0357` | `<= 0.08` | `PASS` |
| `real_world_false_mismatch` | `NOT RUN (0 check photos supplied)` | `<= 0.03` | `FAIL` |
| `unrelated_rejection_rate` | `0.7833` | `>= 0.95` | `FAIL` |
| `cpu_p95_latency_ms` | `47.29` | `<= 500.0` | `PASS` |
| `rss_memory_mb` | `343.23` | `<= 500.0` | `PASS` |

## Per-Class Test Metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `pothole` | 0.9859 | 0.9589 | 0.9722 | 73 |
| `garbage` | 0.9167 | 0.8462 | 0.8800 | 26 |
| `other` | 0.8600 | 0.9348 | 0.8958 | 46 |

## Confusion Matrix (`[pothole, garbage, other]`)
```json
[[70, 0, 3], [0, 22, 4], [1, 2, 43]]
```

## Slice Metrics (`test`)
| Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `dark_luma_lt_70` | 4 | 1.0 | 1.0 |
| `dim_luma_lt_110` | 38 | 0.9474 | 0.9238 |
| `small_res_lt_600` | 25 | 0.92 | 0.8525 |
| `large_res_ge_1000` | 46 | 0.9348 | 0.9284 |
| `blur_lt_200` | 12 | 1.0 | 1.0 |
| `whatsapp_recompressed_test` | 145 | 0.931 | 0.9204 |