# AI Vision Evaluation Benchmark (Go-24)

This directory contains offline evaluation scripts and dataset metadata for assessing Gemini vision models (`gemini-2.5-flash`) on civic defect classification.

## Directory Structure
```
backend/eval/
├── README.md               # This specification & evaluation guide
├── dataset.json            # Ground truth annotations
└── *.jpg                   # Labeled test images (gitignored)
```

## Ground Truth Schema (`dataset.json`)
```json
[
  {
    "filename": "pothole_01.jpg",
    "claimed_category": "pothole",
    "ground_truth_category": "pothole",
    "ground_truth_severity": "high",
    "is_synthetic": false
  },
  {
    "filename": "synthetic_garbage_02.jpg",
    "claimed_category": "garbage",
    "ground_truth_category": "garbage",
    "ground_truth_severity": "medium",
    "is_synthetic": true
  }
]
```

## Running Evaluation
Run the evaluation script from the repository root:
```bash
python backend/scripts/eval_ai_vision.py
```

### Options
- `--provider`: `fake` (dry run / offline) or `gemini` (live API). Default is resolved from `AI_PROVIDER` in `.env`.
- `--dataset`: Path to ground truth JSON file (defaults to `backend/eval/dataset.json`).
- `--output`: Path to write JSON results summary (defaults to `backend/eval/results.json`).

## Evaluation Metrics
1. **Category Accuracy**: % of test images where AI detected category matches `ground_truth_category`.
2. **Category Mismatch Precision & Recall**: Accuracy in detecting when claimed category does not match visual reality.
3. **Severity Alignment**: Confusion matrix and alignment rate across `low`, `medium`, and `high`.
4. **Synthetic Image Detection**: Precision and recall for AI-generated / spoofed photos.
5. **Latency & Reliability**: Average call latency (ms) and error/timeout rates.

## Privacy & Data Handling
- Images evaluated must only be sanitized public copies with no EXIF GPS and no citizen personal information.
- Ground truth images must adhere to CC-BY or public municipal dataset licenses.
