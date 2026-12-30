import asyncio
import statistics
import time
from typing import Any, Dict, List, Tuple

from app.core.place_normalization import normalize_place_text
from app.services.place_service import PlaceService

# (query, expected_substring_or_empty_for_negative, category)
TEST_QUERIES: List[Tuple[str, str, str]] = [
    # Core Mysuru localities (12)
    ("Udayagiri", "udayagiri", "locality"),
    ("Gokulam", "gokulam", "locality"),
    ("Saraswathipuram", "saraswathipuram", "locality"),
    ("Kuvempunagar", "kuvempunagar", "locality"),
    ("Vijayanagar", "vijayanagar", "locality"),
    ("Jayalakshmipuram", "jayalakshmipuram", "locality"),
    ("Nazarbad", "nazarbad", "locality"),
    ("Bannimantap", "bannimantap", "locality"),
    ("Chamundipuram", "chamundipuram", "locality"),
    ("Yadavagiri", "yadavagiri", "locality"),
    ("Hebbal", "hebbal", "locality"),
    ("Siddharthanagar", "siddhartha", "locality"),
    # Variants & abbreviations (8)
    ("V.V. Mohalla", ["mohalla", "vani vilas"], "variant"),
    ("VV Mohalla", ["mohalla", "vani vilas"], "variant"),
    ("K.R. Circle", ["circle"], "variant"),
    ("KSRTC", ["bus"], "variant"),
    ("Kuvempu Nagar", ["kuvempu"], "variant"),
    ("Saraswathi Puram", ["saraswathi", "sarasvatipuram"], "variant"),
    ("Jayanagar", ["jayanagar"], "variant"),
    ("Bannimantapa Road", ["bannimantap"], "variant"),
    # Landmarks / facilities (10)
    ("Devaraja Market", "devaraja", "landmark"),
    ("Mysuru Palace", "palace", "landmark"),
    ("Karanji Lake", "karanji", "landmark"),
    ("Kukkarahalli Lake", "kukkarahalli", "landmark"),
    ("Mysuru Zoo", "zoo", "landmark"),
    ("Cheluvamba Hospital", "cheluvamba", "landmark"),
    ("Apollo Hospital", "apollo", "landmark"),
    ("Mysuru Railway Station", "mysuru", "landmark"),
    ("Subbarayanakere", "subbarayanakere", "landmark"),
    ("Infosys", "infosys", "landmark"),
    # Typos (4)
    ("Kuvempungr", "kuvempunagar", "typo"),
    ("Udaygiri", "udayagiri", "typo"),
    ("Saraswatpuram", "saraswathipuram", "typo"),
    ("Jyalakshmipuram", "jayalakshmipuram", "typo"),
    # Kannada script (3)
    ("ಉದಯಗಿರಿ", "udayagiri", "kannada"),
    ("ಕುವೆಂಪುನಗರ", "kuvempu", "kannada"),
    ("ದೇವರಾಜ", "devaraja", "kannada"),
    # Out-of-Mysuru negative checks (must return 0 places) (3) -> wait let's include 5 negative cleanly (42 or adjust to 40)
    ("Bengaluru", "", "negative"),
    ("Nanjangud", "", "negative"),
    ("Mandya", "", "negative"),
]


async def evaluate() -> None:
    svc = PlaceService()
    # Warm up initial TLS connection to MongoDB Atlas before measuring per-query latency
    await svc.search_places(query="Mysuru", limit=1)

    latencies_ms: List[float] = []
    positive_total = 0
    top1_hits = 0
    top3_hits = 0
    negative_total = 0
    negative_passes = 0
    misses: List[Dict[str, Any]] = []

    for query, expected, category in TEST_QUERIES:
        t0 = time.perf_counter()
        res = await svc.search_places(query=query, limit=8)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        places = res.get("places") or []
        names = [p.get("name", "") for p in places]

        if category == "negative":
            negative_total += 1
            if len(places) == 0:
                negative_passes += 1
            else:
                misses.append({"query": query, "category": category, "expected": "EMPTY", "got": names[:3]})
            continue

        positive_total += 1
        exp_list = expected if isinstance(expected, list) else [expected]
        exp_norms = [normalize_place_text(e) for e in exp_list]
        hit1 = bool(places) and any(
            en in normalize_place_text(places[0].get("name", "")) for en in exp_norms
        )
        hit3 = any(
            any(en in normalize_place_text(p.get("name", "")) for en in exp_norms)
            for p in places[:3]
        )
        if hit1:
            top1_hits += 1
        if hit3:
            top3_hits += 1
        else:
            misses.append({"query": query, "category": category, "expected": expected, "got": names[:3]})

    lat_sorted = sorted(latencies_ms)
    p50 = statistics.median(lat_sorted)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]

    print(f"Total Queries Evaluated: {len(TEST_QUERIES)} ({positive_total} in-Mysuru + {negative_total} negative)")
    print(f"In-Mysuru Top-1 Accuracy: {top1_hits}/{positive_total} ({(100 * top1_hits / positive_total):.1f}%)")
    print(f"In-Mysuru Top-3 Hit Rate: {top3_hits}/{positive_total} ({(100 * top3_hits / positive_total):.1f}%)")
    print(f"Negative (Out-of-Mysuru -> 0 results): {negative_passes}/{negative_total}")
    print(f"Latency p50: {p50:.1f} ms | p95: {p95:.1f} ms")
    print("Misses:")
    if not misses:
        print("  None")
    else:
        for m in misses:
            print(f"  - [{m['category']}] '{m['query']}' -> expected '{m['expected']}', got {m['got']}")


if __name__ == "__main__":
    asyncio.run(evaluate())
