# Evaluation Report — `v0.2.0-multiscale_mlp_wide` (`multiscale_mlp_wide`)

- **Dataset Hash:** `9d0eaee62a6cbfb2` | **Train/Val/Test:** `722 / 145 / 145` (clean deduped)
- **Temperature (fitted on `val`):** `2.6835` | **Val ECE (raw -> cal):** `0.0907` -> `0.1126`
- **Open-Set Rule (tuned on `val`):** reject_conf=`0.0`, min_margin=`0.1`
- **Held-Out Test:** Accuracy `0.7931`, Macro-F1 `0.755` (95% CI `[0.677, 0.8335]`), Test ECE `0.0429`
- **Bootstrap 95% CIs (n=1000):** `{"macro_f1_95ci": [0.677, 0.8335], "recall_pothole_95ci": [0.7808, 0.9365], "recall_garbage_95ci": [0.4167, 0.8077], "recall_other_95ci": [0.6667, 0.9091]}`
- **ONNX Parity (`50` images):** `2.88e-04` | **Cold load:** `5.44 ms` | **Single 2-vCPU p50/p95:** `21.26/48.14 ms` | **2-Concurrent p50/p95:** `28.55/45.79 ms` | **RSS:** `247.44 MB`

## Promotion Gates
| Gate | Actual | Target | Result |
|---|---:|---|---|
| `test_macro_f1` | `0.755` | `>= 0.9` | `FAIL` |
| `recall_pothole` | `0.863` | `>= 0.88` | `FAIL` |
| `recall_garbage` | `0.6154` | `>= 0.88` | `FAIL` |
| `recall_other` | `0.7826` | `>= 0.85` | `FAIL` |
| `calibrated_ece` | `0.0429` | `<= 0.08` | `PASS` |
| `real_world_false_mismatch` | `NOT RUN (0 check photos supplied)` | `<= 0.03` | `FAIL` |
| `unrelated_rejection_rate` | `0.55` | `>= 0.95` | `FAIL` |
| `cpu_p95_latency_ms` | `48.14` | `<= 500.0` | `PASS` |
| `rss_memory_mb` | `247.44` | `<= 500.0` | `PASS` |

## Per-Class Test Metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `pothole` | 0.8873 | 0.8630 | 0.8750 | 73 |
| `garbage` | 0.6667 | 0.6154 | 0.6400 | 26 |
| `other` | 0.7200 | 0.7826 | 0.7500 | 46 |

## Confusion Matrix (`[pothole, garbage, other]`)
```json
[[63, 1, 9], [5, 16, 5], [3, 7, 36]]
```

## Slice Metrics (`test`)
| Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `dark_luma_lt_70` | 4 | 0.75 | 0.5556 |
| `dim_luma_lt_110` | 38 | 0.8158 | 0.6819 |
| `small_res_lt_600` | 25 | 0.84 | 0.7693 |
| `large_res_ge_1000` | 46 | 0.8043 | 0.7879 |
| `blur_lt_200` | 12 | 1.0 | 1.0 |
| `whatsapp_recompressed_test` | 145 | 0.8138 | 0.7705 |

## Calibration Reliability (`test`, 10 bins)
| Bin | Count | Avg Conf | Avg Acc |
|---|---:|---:|---:|
| 0.0-0.1 | 0 | None | None |
| 0.1-0.2 | 0 | None | None |
| 0.2-0.3 | 0 | None | None |
| 0.3-0.4 | 3 | 0.3641 | 1.0 |
| 0.4-0.5 | 8 | 0.4596 | 0.375 |
| 0.5-0.6 | 14 | 0.5468 | 0.5714 |
| 0.6-0.7 | 12 | 0.6483 | 0.5833 |
| 0.7-0.8 | 13 | 0.7462 | 0.6923 |
| 0.8-0.9 | 23 | 0.8598 | 0.8261 |
| 0.9-1.0 | 72 | 0.9589 | 0.9444 |

## Worst 30 Test Errors (paths only)
| File | True | Predicted | Confidence |
|---|---|---|---:|
| `Go-24 dataset/train/road crack/000042.jpg` | `pothole` | `garbage` | 0.9692 |
| `Go-24 dataset/train/garbage dump/000187.jpg` | `garbage` | `other` | 0.9521 |
| `Go-24 dataset/validation/garbage dump/000085.jpg` | `garbage` | `pothole` | 0.9075 |
| `Go-24 dataset/train/garbage dump/000100.jpg` | `garbage` | `pothole` | 0.9037 |
| `Go-24 dataset/train/garbage dump/000135.jpg` | `garbage` | `other` | 0.8941 |
| `Go-24 dataset/validation/broken road/000150.jpg` | `pothole` | `other` | 0.8913 |
| `Go-24 dataset/validation/broken road/000138.jpg` | `pothole` | `other` | 0.8762 |
| `ml/data/other/commons/wc_houses_in_karnataka_001_2ca44b7e.jpg` | `other` | `pothole` | 0.8063 |
| `ml/data/other/commons/wc_shopfronts_in_india_000_50659493.jpg` | `other` | `garbage` | 0.7749 |
| `ml/data/other/commons/wc_trees_in_india_011_0a0fbc06.jpg` | `other` | `garbage` | 0.7153 |
| `Go-24 dataset/train/garbage dump/000050.jpg` | `garbage` | `other` | 0.7144 |
| `ml/data/other/commons/wc_houses_in_karnataka_004_214d5ec6.jpg` | `other` | `garbage` | 0.7086 |
| `Go-24 dataset/validation/garbage dump/000190.jpg` | `garbage` | `pothole` | 0.6730 |
| `Go-24 dataset/train/road crack/000019.png` | `pothole` | `other` | 0.6698 |
| `ml/data/other/commons/wc_trees_in_india_008_44f28d0e.jpg` | `other` | `pothole` | 0.6535 |
| `ml/data/other/commons/wc_buses_in_india_020_827120f4.jpg` | `other` | `garbage` | 0.6288 |
| `Go-24 dataset/train/garbage dump/000204.jpg` | `garbage` | `pothole` | 0.6080 |
| `ml/data/other/commons/wc_asphalt_roads_028_c0c61898.jpg` | `other` | `pothole` | 0.5703 |
| `Go-24 dataset/train/broken road/000227.jpg` | `pothole` | `other` | 0.5668 |
| `Go-24 dataset/validation/garbage dump/000206.jpg` | `garbage` | `pothole` | 0.5662 |
| `Go-24 dataset/train/broken road/000063.jpg` | `pothole` | `other` | 0.5334 |
| `ml/data/other/commons/wc_buses_in_india_008_43206d7a.jpg` | `other` | `garbage` | 0.5267 |
| `Go-24 dataset/train/road crack/000134.jpg` | `pothole` | `other` | 0.5181 |
| `ml/data/other/commons/wc_buses_in_india_037_b3b66f5b.jpg` | `other` | `garbage` | 0.4743 |
| `ml/data/other/commons/wc_bridges_010_6a4644fd.jpg` | `other` | `garbage` | 0.4707 |
| `Go-24 dataset/train/garbage dump/000036.jpg` | `garbage` | `other` | 0.4703 |
| `Go-24 dataset/train/road crack/000220.jpg` | `pothole` | `other` | 0.4642 |
| `Go-24 dataset/train/broken road/000223.jpg` | `pothole` | `other` | 0.2872 |
| `Go-24 dataset/train/broken road/000126.jpg` | `pothole` | `other` | 0.0342 |
| `Go-24 dataset/train/garbage dump/000101.jpg` | `garbage` | `other` | 0.0040 |