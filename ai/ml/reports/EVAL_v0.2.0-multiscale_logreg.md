# Evaluation Report — `v0.2.0-multiscale_logreg` (`multiscale_logreg`)

- **Dataset Hash:** `9d0eaee62a6cbfb2` | **Train/Val/Test:** `722 / 145 / 145` (clean deduped)
- **Temperature (fitted on `val`):** `1.358` | **Val ECE (raw -> cal):** `0.0668` -> `0.0543`
- **Open-Set Rule (tuned on `val`):** reject_conf=`0.0`, min_margin=`0.0`
- **Held-Out Test:** Accuracy `0.8621`, Macro-F1 `0.8431` (95% CI `[0.7748, 0.9048]`), Test ECE `0.0906`
- **Bootstrap 95% CIs (n=1000):** `{"macro_f1_95ci": [0.7748, 0.9048], "recall_pothole_95ci": [0.8529, 0.9737], "recall_garbage_95ci": [0.6471, 0.9475], "recall_other_95ci": [0.675, 0.9184]}`
- **ONNX Parity (`50` images):** `2.18e-04` | **Cold load:** `6.25 ms` | **Single 2-vCPU p50/p95:** `22.4/38.43 ms` | **2-Concurrent p50/p95:** `23.45/38.71 ms` | **RSS:** `244.11 MB`

## Promotion Gates
| Gate | Actual | Target | Result |
|---|---:|---|---|
| `test_macro_f1` | `0.8431` | `>= 0.9` | `FAIL` |
| `recall_pothole` | `0.9178` | `>= 0.88` | `PASS` |
| `recall_garbage` | `0.8077` | `>= 0.88` | `FAIL` |
| `recall_other` | `0.8043` | `>= 0.85` | `FAIL` |
| `calibrated_ece` | `0.0906` | `<= 0.08` | `FAIL` |
| `real_world_false_mismatch` | `NOT RUN (0 check photos supplied)` | `<= 0.03` | `FAIL` |
| `unrelated_rejection_rate` | `0.5333` | `>= 0.95` | `FAIL` |
| `cpu_p95_latency_ms` | `38.43` | `<= 500.0` | `PASS` |
| `rss_memory_mb` | `244.11` | `<= 500.0` | `PASS` |

## Per-Class Test Metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `pothole` | 0.8933 | 0.9178 | 0.9054 | 73 |
| `garbage` | 0.7778 | 0.8077 | 0.7925 | 26 |
| `other` | 0.8605 | 0.8043 | 0.8315 | 46 |

## Confusion Matrix (`[pothole, garbage, other]`)
```json
[[67, 2, 4], [3, 21, 2], [5, 4, 37]]
```

## Slice Metrics (`test`)
| Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `dark_luma_lt_70` | 4 | 0.5 | 0.2667 |
| `dim_luma_lt_110` | 38 | 0.7632 | 0.696 |
| `small_res_lt_600` | 25 | 0.88 | 0.8125 |
| `large_res_ge_1000` | 46 | 0.8913 | 0.8792 |
| `blur_lt_200` | 12 | 1.0 | 1.0 |
| `whatsapp_recompressed_test` | 145 | 0.869 | 0.8483 |

## Calibration Reliability (`test`, 10 bins)
| Bin | Count | Avg Conf | Avg Acc |
|---|---:|---:|---:|
| 0.0-0.1 | 0 | None | None |
| 0.1-0.2 | 0 | None | None |
| 0.2-0.3 | 0 | None | None |
| 0.3-0.4 | 2 | 0.3874 | 0.0 |
| 0.4-0.5 | 2 | 0.4705 | 0.5 |
| 0.5-0.6 | 19 | 0.5537 | 0.8421 |
| 0.6-0.7 | 22 | 0.6538 | 0.7273 |
| 0.7-0.8 | 25 | 0.7545 | 0.88 |
| 0.8-0.9 | 36 | 0.8467 | 0.8611 |
| 0.9-1.0 | 39 | 0.9602 | 1.0 |

## Worst 20 Test Errors (paths only)
| File | True | Predicted | Confidence |
|---|---|---|---:|
| `Go-24 dataset/validation/broken road/000138.jpg` | `pothole` | `other` | 0.8667 |
| `ml/data/other/commons/wc_trees_in_india_008_44f28d0e.jpg` | `other` | `pothole` | 0.8518 |
| `Go-24 dataset/train/garbage dump/000135.jpg` | `garbage` | `other` | 0.8514 |
| `ml/data/other/commons/wc_bridges_008_be885fb5.jpg` | `other` | `garbage` | 0.8393 |
| `Go-24 dataset/train/garbage dump/000100.jpg` | `garbage` | `pothole` | 0.8368 |
| `Go-24 dataset/train/garbage dump/000187.jpg` | `garbage` | `other` | 0.7850 |
| `Go-24 dataset/train/road crack/000042.jpg` | `pothole` | `garbage` | 0.7431 |
| `ml/data/other/commons/wc_houses_in_karnataka_001_2ca44b7e.jpg` | `other` | `pothole` | 0.7086 |
| `Go-24 dataset/train/broken road/000175.jpg` | `pothole` | `other` | 0.6803 |
| `ml/data/other/commons/wc_shopfronts_in_india_000_50659493.jpg` | `other` | `garbage` | 0.6768 |
| `ml/data/other/commons/wc_asphalt_roads_028_c0c61898.jpg` | `other` | `pothole` | 0.6735 |
| `ml/data/other/commons/wc_bridges_034_022bb395.jpg` | `other` | `pothole` | 0.6681 |
| `ml/data/other/commons/wc_houses_in_karnataka_004_214d5ec6.jpg` | `other` | `garbage` | 0.6542 |
| `Go-24 dataset/validation/garbage dump/000206.jpg` | `garbage` | `pothole` | 0.6112 |
| `Go-24 dataset/train/road crack/000139.jpg` | `pothole` | `other` | 0.5874 |
| `ml/data/other/commons/wc_trees_in_india_011_0a0fbc06.jpg` | `other` | `garbage` | 0.5534 |
| `Go-24 dataset/train/broken road/000126.jpg` | `pothole` | `garbage` | 0.5437 |
| `Go-24 dataset/train/broken road/000223.jpg` | `pothole` | `other` | 0.4860 |
| `ml/data/other/commons/wc_domestic_cats_002_a83303ba.jpg` | `other` | `pothole` | 0.3912 |
| `Go-24 dataset/train/garbage dump/000204.jpg` | `garbage` | `pothole` | 0.3837 |