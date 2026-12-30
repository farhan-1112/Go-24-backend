"""Controlled progressive load & latency benchmark against the running Go-24 dev stack.

Safety guarantees:
  - Read-only HTTP requests ONLY (zero writes, zero complaint mutations, zero emails).
  - Progressive concurrency: 1 -> 5 -> 10 -> 20 (max 40 requests per tier).
  - Measures RPS, avg, p50, p95, p99 latency, and error rate per endpoint.
  - Also benchmarks local ONNX v0.6.0 inference latency if requested (--with-ai).
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from typing import Any, Dict, List

import httpx


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


async def bench_endpoint(
    client: httpx.AsyncClient,
    name: str,
    url: str,
    expected_status: int,
    concurrency: int,
    total_requests: int,
) -> Dict[str, Any]:
    latencies: List[float] = []
    errors = 0
    sem = asyncio.Semaphore(concurrency)

    async def _one() -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await client.get(url)
                if r.status_code != expected_status:
                    errors += 1
            except Exception:
                errors += 1
            finally:
                latencies.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    await asyncio.gather(*(_one() for _ in range(total_requests)))
    elapsed = max(1e-6, time.perf_counter() - t_start)

    return {
        "endpoint": name,
        "concurrency": concurrency,
        "requests": total_requests,
        "rps": round(total_requests / elapsed, 2),
        "errors": errors,
        "error_rate_pct": round((errors / total_requests) * 100.0, 2),
        "avg_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "p99_ms": _percentile(latencies, 99),
    }


async def run_all(base_url: str, with_ai: bool) -> Dict[str, Any]:
    targets = [
        ("readyz", f"{base_url}/readyz", 200),
        ("priority_config", f"{base_url}/api/v1/priority/config", 200),
        ("auth_guard_officer", f"{base_url}/api/v1/officer/complaints", 401),
        ("places_search_mysuru", f"{base_url}/api/v1/meta/places/search?q=Mysore", 200),
        ("sensitive_osm_nearby", f"{base_url}/api/v1/priority/sensitive-locations?lat=12.3052&lng=76.6552&radius_m=500", 200),
    ]
    tiers = [(1, 10), (5, 20), (10, 30), (20, 40)]
    results: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        for name, url, exp in targets:
            # Skip unauthenticated sensitive_locations gracefully if auth-gated
            probe = await client.get(url)
            exp_actual = probe.status_code if name == "sensitive_osm_nearby" and probe.status_code in (200, 401) else exp
            for conc, nreq in tiers:
                res = await bench_endpoint(client, name, url, exp_actual, conc, nreq)
                res["expected_status"] = exp_actual
                results.append(res)
                print(
                    f"{name:22s} c={conc:2d} n={nreq:2d} status={exp_actual} "
                    f"rps={res['rps']:6.1f} avg={res['avg_ms']:6.1f}ms "
                    f"p50={res['p50_ms']:6.1f}ms p95={res['p95_ms']:6.1f}ms "
                    f"p99={res['p99_ms']:6.1f}ms err={res['errors']}"
                )

    ai_bench: Dict[str, Any] = {}
    if with_ai:
        import io
        import sys
        from pathlib import Path

        from PIL import Image

        backend_dir = Path(__file__).resolve().parent.parent
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
        from app.services.ai.go24_v06_provider import Go24V06Provider

        buf = io.BytesIO()
        Image.new("RGB", (640, 480), (120, 120, 120)).save(buf, format="JPEG", quality=85)
        sample = buf.getvalue()
        prov = Go24V06Provider()
        # Warm-up
        await prov.analyse(sample, claimed_category="pothole")
        times: List[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            await prov.analyse(sample, claimed_category="pothole")
            times.append((time.perf_counter() - t0) * 1000.0)
        ai_bench = {
            "model_version": prov.model_version,
            "runs": len(times),
            "avg_ms": round(statistics.mean(times), 2),
            "p50_ms": _percentile(times, 50),
            "p95_ms": _percentile(times, 95),
            "p99_ms": _percentile(times, 99),
        }
        print(f"AI_ONNX_BENCH={ai_bench}")

    return {"base_url": base_url, "http_results": results, "ai_bench": ai_bench}


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled read-only load test for Go-24 dev stack.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--with-ai", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_all(args.base_url.rstrip("/"), args.with_ai))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
