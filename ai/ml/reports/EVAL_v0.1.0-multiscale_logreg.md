# Evaluation Report — `v0.1.0-multiscale_logreg` (`multiscale_logreg`)

- **Dataset Hash:** `75280be2aa1f0484` | **Train/Val/Test:** `496 / 100 / 99` (clean deduped)
- **Temperature (fitted on `val`):** `0.9343` | **Val ECE (raw -> cal):** `0.0534` -> `0.0641`
- **Held-Out Test:** Accuracy `0.9091`, Macro-F1 `0.8841`, Test ECE `0.0431`
- **ONNX Parity (`50` images):** `1.17e-05` | **Latency p50/p95:** `25.1/97.79 ms` | **RSS:** `0.0 MB`

## Promotion Gates
| Gate | Actual | Target | Result |
|---|---:|---|---|
| `test_macro_f1` | `0.8841` | `>= 0.9` | `FAIL` |
| `recall_pothole` | `0.9315` | `>= 0.88` | `PASS` |
| `recall_garbage` | `0.8462` | `>= 0.88` | `FAIL` |
| `calibrated_ece` | `0.0431` | `<= 0.08` | `PASS` |
| `real_world_false_mismatch` | `NOT RUN (0 check photos supplied)` | `<= 0.03` | `FAIL` |
| `unrelated_rejection_rate` | `NOT RUN (0 check photos supplied)` | `>= 0.95` | `FAIL` |
| `cpu_p95_latency_ms` | `97.79` | `<= 500.0` | `PASS` |
| `rss_memory_mb` | `0.0` | `<= 500.0` | `PASS` |

## Per-Class Test Metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `pothole` | 0.9444 | 0.9315 | 0.9379 | 73 |
| `garbage` | 0.8148 | 0.8462 | 0.8302 | 26 |
| `other` | 0.0000 | 0.0000 | 0.0000 | 0 |

## Confusion Matrix (`[pothole, garbage, other]`)
```json
[[68, 5, 0], [4, 22, 0], [0, 0, 0]]
```

## Slice Metrics (`test`)
| Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `dark_luma_lt_70` | 1 | 1.0 | 1.0 |
| `dim_luma_lt_110` | 33 | 0.8788 | 0.8187 |
| `small_res_lt_600` | 19 | 0.9474 | 0.936 |
| `large_res_ge_1000` | 40 | 0.9 | 0.886 |
| `blur_lt_200` | 0 | None | None |
| `whatsapp_recompressed_test` | 99 | 0.9192 | 0.893 |

## Calibration Reliability (`test`, 10 bins)
| Bin | Count | Avg Conf | Avg Acc |
|---|---:|---:|---:|
| 0.0-0.1 | 0 | None | None |
| 0.1-0.2 | 0 | None | None |
| 0.2-0.3 | 0 | None | None |
| 0.3-0.4 | 0 | None | None |
| 0.4-0.5 | 0 | None | None |
| 0.5-0.6 | 5 | 0.5365 | 0.6 |
| 0.6-0.7 | 4 | 0.6482 | 0.5 |
| 0.7-0.8 | 13 | 0.7369 | 0.6923 |
| 0.8-0.9 | 13 | 0.8491 | 0.9231 |
| 0.9-1.0 | 64 | 0.9716 | 1.0 |

## Worst 9 Test Errors (paths only)
| File | True | Predicted | Confidence |
|---|---|---|---:|
| `Go-24 dataset/train/garbage dump/000173.jpg` | `garbage` | `pothole` | 0.8625 |
| `Go-24 dataset/train/garbage dump/000019.jpg` | `garbage` | `pothole` | 0.7339 |
| `Go-24 dataset/train/road crack/000185.jpg` | `pothole` | `garbage` | 0.7234 |
| `Go-24 dataset/train/garbage dump/000228.jpg` | `garbage` | `pothole` | 0.7185 |
| `Go-24 dataset/train/broken road/000033.jpg` | `pothole` | `garbage` | 0.7126 |
| `Go-24 dataset/train/road crack/000069.jpg` | `pothole` | `garbage` | 0.6378 |
| `Go-24 dataset/train/pothole/000126.jpg` | `pothole` | `garbage` | 0.6370 |
| `Go-24 dataset/train/garbage dump/000002.jpg` | `garbage` | `pothole` | 0.5233 |
| `Go-24 dataset/validation/pothole/000122.jpg` | `pothole` | `garbage` | 0.5071 |