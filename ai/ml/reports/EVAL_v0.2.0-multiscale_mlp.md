# Evaluation Report — `v0.2.0-multiscale_mlp` (`multiscale_mlp`)

- **Dataset Hash:** `9d0eaee62a6cbfb2` | **Train/Val/Test:** `722 / 145 / 145` (clean deduped)
- **Temperature (fitted on `val`):** `1.6401` | **Val ECE (raw -> cal):** `0.0818` -> `0.0652`
- **Open-Set Rule (tuned on `val`):** reject_conf=`0.45`, min_margin=`0.0`
- **Held-Out Test:** Accuracy `0.8`, Macro-F1 `0.7657` (95% CI `[0.6838, 0.8357]`), Test ECE `0.0539`
- **Bootstrap 95% CIs (n=1000):** `{"macro_f1_95ci": [0.6838, 0.8357], "recall_pothole_95ci": [0.7812, 0.9342], "recall_garbage_95ci": [0.4615, 0.8335], "recall_other_95ci": [0.6585, 0.9033]}`
- **ONNX Parity (`50` images):** `9.23e-05` | **Cold load:** `8.84 ms` | **Single 2-vCPU p50/p95:** `20.34/42.41 ms` | **2-Concurrent p50/p95:** `20.82/33.44 ms` | **RSS:** `243.87 MB`

## Promotion Gates
| Gate | Actual | Target | Result |
|---|---:|---|---|
| `test_macro_f1` | `0.7657` | `>= 0.9` | `FAIL` |
| `recall_pothole` | `0.863` | `>= 0.88` | `FAIL` |
| `recall_garbage` | `0.6538` | `>= 0.88` | `FAIL` |
| `recall_other` | `0.7826` | `>= 0.85` | `FAIL` |
| `calibrated_ece` | `0.0539` | `<= 0.08` | `PASS` |
| `real_world_false_mismatch` | `NOT RUN (0 check photos supplied)` | `<= 0.03` | `FAIL` |
| `unrelated_rejection_rate` | `0.55` | `>= 0.95` | `FAIL` |
| `cpu_p95_latency_ms` | `42.41` | `<= 500.0` | `PASS` |
| `rss_memory_mb` | `243.87` | `<= 500.0` | `PASS` |

## Per-Class Test Metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `pothole` | 0.8750 | 0.8630 | 0.8690 | 73 |
| `garbage` | 0.6538 | 0.6538 | 0.6538 | 26 |
| `other` | 0.7660 | 0.7826 | 0.7742 | 46 |

## Confusion Matrix (`[pothole, garbage, other]`)
```json
[[63, 2, 8], [6, 17, 3], [3, 7, 36]]
```

## Slice Metrics (`test`)
| Slice | Count | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `dark_luma_lt_70` | 4 | 0.5 | 0.2667 |
| `dim_luma_lt_110` | 38 | 0.7632 | 0.6356 |
| `small_res_lt_600` | 25 | 0.8 | 0.7246 |
| `large_res_ge_1000` | 46 | 0.7826 | 0.7674 |
| `blur_lt_200` | 12 | 1.0 | 1.0 |
| `whatsapp_recompressed_test` | 145 | 0.8276 | 0.7906 |

## Calibration Reliability (`test`, 10 bins)
| Bin | Count | Avg Conf | Avg Acc |
|---|---:|---:|---:|
| 0.0-0.1 | 0 | None | None |
| 0.1-0.2 | 0 | None | None |
| 0.2-0.3 | 0 | None | None |
| 0.3-0.4 | 1 | 0.382 | 0.0 |
| 0.4-0.5 | 6 | 0.4436 | 0.5 |
| 0.5-0.6 | 10 | 0.5452 | 0.2 |
| 0.6-0.7 | 14 | 0.6368 | 0.6429 |
| 0.7-0.8 | 11 | 0.7599 | 0.5455 |
| 0.8-0.9 | 31 | 0.8586 | 0.8387 |
| 0.9-1.0 | 72 | 0.9641 | 0.9722 |

## Worst 29 Test Errors (paths only)
| File | True | Predicted | Confidence |
|---|---|---|---:|
| `Go-24 dataset/train/road crack/000042.jpg` | `pothole` | `garbage` | 0.9545 |
| `Go-24 dataset/validation/broken road/000138.jpg` | `pothole` | `other` | 0.9234 |
| `Go-24 dataset/train/garbage dump/000187.jpg` | `garbage` | `other` | 0.8838 |
| `Go-24 dataset/train/garbage dump/000100.jpg` | `garbage` | `pothole` | 0.8645 |
| `Go-24 dataset/train/garbage dump/000135.jpg` | `garbage` | `other` | 0.8512 |
| `ml/data/other/commons/wc_houses_in_karnataka_001_2ca44b7e.jpg` | `other` | `pothole` | 0.8472 |
| `ml/data/other/commons/wc_trees_in_india_008_44f28d0e.jpg` | `other` | `pothole` | 0.8093 |
| `Go-24 dataset/validation/broken road/000150.jpg` | `pothole` | `other` | 0.7741 |
| `ml/data/other/commons/wc_shopfronts_in_india_000_50659493.jpg` | `other` | `garbage` | 0.7561 |
| `ml/data/other/commons/wc_asphalt_roads_028_c0c61898.jpg` | `other` | `pothole` | 0.7413 |
| `Go-24 dataset/validation/garbage dump/000190.jpg` | `garbage` | `pothole` | 0.7377 |
| `ml/data/other/commons/wc_buses_in_india_037_b3b66f5b.jpg` | `other` | `garbage` | 0.7101 |
| `ml/data/other/commons/wc_houses_in_karnataka_004_214d5ec6.jpg` | `other` | `garbage` | 0.6838 |
| `Go-24 dataset/train/broken road/000126.jpg` | `pothole` | `garbage` | 0.6721 |
| `Go-24 dataset/train/garbage dump/000050.jpg` | `garbage` | `other` | 0.6626 |
| `Go-24 dataset/train/garbage dump/000204.jpg` | `garbage` | `pothole` | 0.6214 |
| `ml/data/other/commons/wc_trees_in_india_011_0a0fbc06.jpg` | `other` | `garbage` | 0.6115 |
| `ml/data/other/commons/wc_buses_in_india_020_827120f4.jpg` | `other` | `garbage` | 0.5820 |
| `ml/data/other/commons/wc_bridges_010_6a4644fd.jpg` | `other` | `garbage` | 0.5592 |
| `Go-24 dataset/validation/garbage dump/000206.jpg` | `garbage` | `pothole` | 0.5374 |
| `Go-24 dataset/train/broken road/000175.jpg` | `pothole` | `other` | 0.5374 |
| `Go-24 dataset/train/road crack/000019.png` | `pothole` | `other` | 0.5338 |
| `Go-24 dataset/train/garbage dump/000024.jpg` | `garbage` | `pothole` | 0.5306 |
| `Go-24 dataset/validation/garbage dump/000085.jpg` | `garbage` | `pothole` | 0.5206 |
| `Go-24 dataset/train/broken road/000227.jpg` | `pothole` | `other` | 0.5075 |
| `ml/data/other/commons/wc_bridges_023_f004fea3.jpg` | `other` | `garbage` | 0.4664 |
| `Go-24 dataset/train/broken road/000223.jpg` | `pothole` | `other` | 0.3820 |
| `Go-24 dataset/train/road crack/000220.jpg` | `pothole` | `other` | 0.2985 |
| `Go-24 dataset/validation/broken road/000080.jpg` | `pothole` | `other` | 0.1076 |