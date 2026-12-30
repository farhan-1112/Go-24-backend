# Evaluation Report — `v0.1.0-multiscale_mlp` (`multiscale_mlp`)

- **Dataset Hash:** `75280be2aa1f0484` | **Train/Val/Test:** `496 / 100 / 99` (clean deduped)
- **Temperature (fitted on `val`):** `2.2448` | **Val ECE (raw -> cal):** `0.0531` -> `0.0367`
- **Held-Out Test:** Accuracy `0.9293`, Macro-F1 `0.9051`, Test ECE `0.0518`
- **ONNX Parity (`50` images):** `4.53e-05` | **Latency p50/p95:** `165.01/691.84 ms` | **RSS:** `0.0 MB`

## Promotion Gates
| Gate | Actual | Target | Result |
|---|---:|---|---|
| `test_macro_f1` | `0.9051` | `>= 0.9` | `PASS` |
| `recall_pothole` | `0.9726` | `>= 0.88` | `PASS` |
| `recall_garbage` | `0.8077` | `>= 0.88` | `FAIL` |
| `calibrated_ece` | `0.0518` | `<= 0.08` | `PASS` |
| `real_world_false_mismatch` | `NOT RUN (0 check photos supplied)` | `<= 0.03` | `FAIL` |
| `unrelated_rejection_rate` | `NOT RUN (0 check photos supplied)` | `>= 0.95` | `FAIL` |
| `cpu_p95_latency_ms` | `691.84` | `<= 500.0` | `FAIL` |
| `rss_memory_mb` | `0.0` | `<= 500.0` | `PASS` |

## Per-Class Test Metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `pothole` | 0.9342 | 0.9726 | 0.9530 | 73 |
| `garbage` | 0.9130 | 0.8077 | 0.8571 | 26 |
| `other` | 0.0000 | 0.0000 | 0.0000 | 0 |

## Confusion Matrix (`[pothole, garbage, other]`)
```json
[[71, 2, 0], [5, 21, 0], [0, 0, 0]]
```

## Slice Metrics (`test`)
| Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `dark_luma_lt_70` | 1 | 1.0 | 1.0 |
| `dim_luma_lt_110` | 33 | 0.9091 | 0.8563 |
| `small_res_lt_600` | 19 | 1.0 | 1.0 |
| `large_res_ge_1000` | 40 | 0.875 | 0.8545 |
| `blur_lt_200` | 0 | None | None |
| `whatsapp_recompressed_test` | 99 | 0.9394 | 0.9175 |

## Calibration Reliability (`test`, 10 bins)
| Bin | Count | Avg Conf | Avg Acc |
|---|---:|---:|---:|
| 0.0-0.1 | 0 | None | None |
| 0.1-0.2 | 0 | None | None |
| 0.2-0.3 | 0 | None | None |
| 0.3-0.4 | 0 | None | None |
| 0.4-0.5 | 0 | None | None |
| 0.5-0.6 | 4 | 0.5551 | 0.5 |
| 0.6-0.7 | 6 | 0.6438 | 1.0 |
| 0.7-0.8 | 13 | 0.7465 | 0.8462 |
| 0.8-0.9 | 15 | 0.8665 | 0.9333 |
| 0.9-1.0 | 61 | 0.9595 | 0.9672 |

## Worst 7 Test Errors (paths only)
| File | True | Predicted | Confidence |
|---|---|---|---:|
| `Go-24 dataset/train/garbage dump/000182.jpg` | `garbage` | `pothole` | 0.9678 |
| `Go-24 dataset/train/garbage dump/000173.jpg` | `garbage` | `pothole` | 0.9330 |
| `Go-24 dataset/train/garbage dump/000228.jpg` | `garbage` | `pothole` | 0.8453 |
| `Go-24 dataset/train/garbage dump/000019.jpg` | `garbage` | `pothole` | 0.7982 |
| `Go-24 dataset/train/road crack/000069.jpg` | `pothole` | `garbage` | 0.7199 |
| `Go-24 dataset/train/garbage dump/000002.jpg` | `garbage` | `pothole` | 0.5994 |
| `Go-24 dataset/train/road crack/000167.jpg` | `pothole` | `garbage` | 0.5254 |