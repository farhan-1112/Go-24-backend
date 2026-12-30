"""Hybrid Graph + DBSCAN clustering with anti-chaining centroid/representative validation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.cluster import DBSCAN

from app.services.clustering.embeddings import CivicTextSimilarityEngine
from app.services.clustering.similarity import DuplicateScoringConfig, compute_pair_similarity


def cluster_complaints_anti_chaining(
    complaints: List[Dict[str, Any]],
    text_engine: CivicTextSimilarityEngine,
    config: Optional[DuplicateScoringConfig] = None,
) -> List[List[str]]:
    """Groups complaints via DBSCAN on combined dissimilarity + strict representative check.

    Prevents DBSCAN chaining (A~B, B~C, A!~C) by requiring every member inside a cluster
    to satisfy minimum similarity against the cluster's representative complaint (medoid).
    """
    cfg = config or DuplicateScoringConfig()
    n = len(complaints)
    if n == 0:
        return []
    if n == 1:
        return [[complaints[0]["tracking_id"]]]

    # Build symmetric precomputed distance matrix = 1 - combined_score
    sim_mat = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            res = compute_pair_similarity(
                complaint_a=complaints[i],
                complaint_b=complaints[j],
                text_engine=text_engine,
                config=cfg,
            )
            s = float(res["combined_score"]) if res["decision"] != "different_issue" else 0.0
            sim_mat[i, j] = s
            sim_mat[j, i] = s

    dist_mat = np.clip(1.0 - sim_mat, 0.0, 1.0)
    eps = max(0.05, 1.0 - cfg.high_confidence_threshold)

    labels = DBSCAN(eps=eps, min_samples=1, metric="precomputed").fit_predict(dist_mat)

    raw_clusters: Dict[int, List[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        raw_clusters[int(lbl)].append(idx)

    # Anti-chaining validation: split any member not sufficiently similar to the cluster medoid
    final_clusters: List[List[str]] = []
    for members in raw_clusters.values():
        if len(members) <= 2:
            if len(members) == 2 and sim_mat[members[0], members[1]] < cfg.high_confidence_threshold:
                final_clusters.append([complaints[members[0]]["tracking_id"]])
                final_clusters.append([complaints[members[1]]["tracking_id"]])
            else:
                final_clusters.append([complaints[m]["tracking_id"] for m in members])
            continue

        # Choose medoid (highest average similarity to other members)
        sub_sim = sim_mat[np.ix_(members, members)]
        rep_pos = int(np.argmax(sub_sim.sum(axis=1)))
        rep_idx = members[rep_pos]

        # Complete-linkage anti-chaining check: every kept member must match the medoid
        # AND every other already-kept member (prevents A~B, B~C, A!~C chaining!).
        kept_indices: List[int] = [rep_idx]
        for m in members:
            if m == rep_idx:
                continue
            all_compatible = True
            for k in kept_indices:
                check = compute_pair_similarity(
                    complaint_a=complaints[k],
                    complaint_b=complaints[m],
                    text_engine=text_engine,
                    config=cfg,
                )
                if check["decision"] != "high_confidence_match":
                    all_compatible = False
                    break
            if all_compatible:
                kept_indices.append(m)
            else:
                # Chained outlier -> keep as separate singleton for safe officer review!
                final_clusters.append([complaints[m]["tracking_id"]])
        final_clusters.append([complaints[idx]["tracking_id"] for idx in kept_indices])

    return final_clusters
