import argparse
import asyncio
import io
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Add backend directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from app.core.config import settings
from app.services.ai.base import AIProvider
from app.services.ai.factory import get_ai_provider, get_fake_ai_provider

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_ai_vision")


def generate_placeholder_image(label: str) -> bytes:
    """Generates a small in-memory JPEG for dry-run evaluation."""
    img = Image.new("RGB", (300, 300), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


async def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    provider_override: str = "fake",
) -> Dict[str, Any]:
    """Runs vision benchmark across labeled dataset."""
    if not dataset_path.is_file():
        logger.error(f"Dataset file not found at: {dataset_path}")
        return {}

    with open(dataset_path, "r", encoding="utf-8") as f:
        records: List[Dict[str, Any]] = json.load(f)

    # Resolve provider
    provider: AIProvider
    if provider_override == "fake":
        provider = get_fake_ai_provider()
    elif provider_override == "gemini":
        settings.AI_PROVIDER = "gemini"
        provider = get_ai_provider()
        if not provider:
            logger.error("Failed to initialize Gemini provider (is GEMINI_API_KEY set?)")
            return {}
    else:
        provider = get_ai_provider() or get_fake_ai_provider()

    logger.info(f"Starting evaluation of {len(records)} items using provider: {type(provider).__name__}")

    eval_dir = dataset_path.parent
    total = len(records)
    category_correct = 0
    severity_correct = 0
    synthetic_correct = 0
    latencies = []
    results = []

    for idx, item in enumerate(records, 1):
        filename = item.get("filename", f"sample_{idx}.jpg")
        img_path = eval_dir / filename

        if img_path.is_file():
            img_bytes = img_path.read_bytes()
        else:
            img_bytes = generate_placeholder_image(filename)

        claimed = item.get("claimed_category", "pothole")
        gt_category = item.get("ground_truth_category", "pothole")
        gt_severity = item.get("ground_truth_severity", "medium")
        gt_synthetic = item.get("is_synthetic", False)

        start_time = time.perf_counter()
        try:
            res = await provider.analyse(img_bytes, claimed)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            latencies.append(elapsed_ms)

            cat_match = res.category == gt_category
            sev_match = res.severity == gt_severity
            syn_match = res.likely_ai_generated == gt_synthetic

            if cat_match:
                category_correct += 1
            if sev_match:
                severity_correct += 1
            if syn_match:
                synthetic_correct += 1

            results.append({
                "item": filename,
                "claimed_category": claimed,
                "ground_truth_category": gt_category,
                "predicted_category": res.category,
                "category_confidence": res.category_confidence,
                "category_match": cat_match,
                "ground_truth_severity": gt_severity,
                "predicted_severity": res.severity,
                "severity_match": sev_match,
                "ground_truth_synthetic": gt_synthetic,
                "predicted_synthetic": res.likely_ai_generated,
                "synthetic_match": syn_match,
                "latency_ms": round(elapsed_ms, 1),
            })
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            latencies.append(elapsed_ms)
            logger.error(f"Error evaluating {filename}: {exc}")
            results.append({
                "item": filename,
                "error": str(exc),
                "latency_ms": round(elapsed_ms, 1),
            })

    # Summary Metrics
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()),
        "provider": type(provider).__name__,
        "model_version": getattr(provider, "model_version", "unknown"),
        "total_evaluated": total,
        "category_accuracy": round((category_correct / total) * 100.0, 1) if total else 0.0,
        "severity_accuracy": round((severity_correct / total) * 100.0, 1) if total else 0.0,
        "synthetic_detection_accuracy": round((synthetic_correct / total) * 100.0, 1) if total else 0.0,
        "avg_latency_ms": round(avg_latency, 1),
        "results": results,
    }

    # Print Report
    print("\n" + "=" * 60)
    print("           GO-24 AI VISION BENCHMARK REPORT")
    print("=" * 60)
    print(f"Provider:              {summary['provider']} ({summary['model_version']})")
    print(f"Total Images:          {summary['total_evaluated']}")
    print(f"Category Accuracy:     {summary['category_accuracy']}%")
    print(f"Severity Accuracy:     {summary['severity_accuracy']}%")
    print(f"Synthetic Accuracy:    {summary['synthetic_detection_accuracy']}%")
    print(f"Average Latency:       {summary['avg_latency_ms']} ms")
    print("=" * 60 + "\n")

    # Save output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary report written to {output_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Go-24 AI Vision Models")
    parser.add_argument(
        "--provider",
        choices=["fake", "gemini", "auto"],
        default="fake",
        help="AI provider to benchmark (default: fake)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("backend/eval/dataset.json"),
        help="Path to evaluation dataset JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("backend/eval/results.json"),
        help="Path to write evaluation results JSON",
    )
    args = parser.parse_args()

    asyncio.run(run_evaluation(args.dataset, args.output, args.provider))
