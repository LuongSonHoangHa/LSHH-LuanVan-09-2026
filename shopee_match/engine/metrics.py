"""Evaluation metrics: Mean F1/Precision/Recall threshold sweeps and Recall@K/Precision@K/mAP@K."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def build_group_sets(label_groups: Sequence[str]) -> List[set[int]]:
    """Return ground-truth index set Y_i (including self i) for every row i."""
    by_group: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(label_groups):
        by_group[str(g)].append(idx)
    group_sets = {g: set(idxs) for g, idxs in by_group.items()}
    return [group_sets[str(g)] for g in label_groups]


def _predict_row(row_sim: np.ndarray, self_idx: int, tau: float, top_k: int) -> set[int]:
    matched = np.where(row_sim >= tau)[0]
    if len(matched) > top_k:
        order = np.argsort(-row_sim[matched], kind="mergesort")[:top_k]
        matched = matched[order]
    pred = set(matched.tolist())
    if self_idx not in pred:
        if len(pred) >= top_k:
            worst = min(pred, key=lambda j: row_sim[j])
            pred.remove(worst)
        pred.add(self_idx)
    return pred


def evaluate_threshold_sweep(
    q_emb: np.ndarray,
    db_emb: np.ndarray,
    label_groups: Sequence[str],
    thresholds: Sequence[float],
    top_k: int = 50,
    chunk_size: int = 512,
) -> List[Dict[str, float]]:
    """Sweep cosine similarity thresholds and return Mean F1 / Precision / Recall per threshold."""
    gt_sets = build_group_sets(label_groups)
    n = len(q_emb)
    acc_f1 = np.zeros(len(thresholds), dtype=np.float64)
    acc_pr = np.zeros(len(thresholds), dtype=np.float64)
    acc_re = np.zeros(len(thresholds), dtype=np.float64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_block = q_emb[start:end] @ db_emb.T
        for local_i in range(end - start):
            global_i = start + local_i
            row_sim = sim_block[local_i]
            true_set = gt_sets[global_i]
            n_true = len(true_set)
            for t_idx, tau in enumerate(thresholds):
                pred = _predict_row(row_sim, global_i, float(tau), top_k)
                tp = len(pred & true_set)
                acc_pr[t_idx] += tp / len(pred)
                acc_re[t_idx] += tp / n_true
                acc_f1[t_idx] += (2.0 * tp) / (len(pred) + n_true)

    results: List[Dict[str, float]] = []
    for t_idx, tau in enumerate(thresholds):
        results.append(
            {
                "threshold": float(tau),
                "mean_f1": float(acc_f1[t_idx] / n),
                "mean_precision": float(acc_pr[t_idx] / n),
                "mean_recall": float(acc_re[t_idx] / n),
            }
        )
    return results


def select_best_threshold(sweep_rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Select optimal threshold maximizing Mean F1 (tie-break higher Precision, then middle tau)."""
    return max(
        sweep_rows,
        key=lambda r: (round(r["mean_f1"], 12), round(r["mean_precision"], 12), -abs(r["threshold"] - 0.60)),
    )


def evaluate_at_threshold(
    q_emb: np.ndarray,
    db_emb: np.ndarray,
    label_groups: Sequence[str],
    tau: float,
    top_k: int = 50,
    chunk_size: int = 512,
) -> Dict[str, float]:
    """Evaluate Mean F1, Precision, and Recall at a fixed threshold tau."""
    rows = evaluate_threshold_sweep(
        q_emb=q_emb,
        db_emb=db_emb,
        label_groups=label_groups,
        thresholds=[tau],
        top_k=top_k,
        chunk_size=chunk_size,
    )
    return rows[0]


def evaluate_ranking(
    q_emb: np.ndarray,
    db_emb: np.ndarray,
    label_groups: Sequence[str],
    ks: Sequence[int] = (1, 5, 10, 50),
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """Compute Recall@K, Precision@K, and mAP@K excluding self-matches over queries with >=1 match."""
    gt_sets = build_group_sets(label_groups)
    n = len(q_emb)
    max_k = min(max(ks), max(0, n - 1))
    recall_sum = {k: 0.0 for k in ks}
    prec_sum = {k: 0.0 for k in ks}
    map_sum = {k: 0.0 for k in ks}
    q_star_count = 0

    if max_k == 0:
        out: Dict[str, Any] = {"num_queries_with_matches": 0}
        for k in ks:
            out[f"recall@{k}"] = 0.0
            out[f"precision@{k}"] = 0.0
            out[f"map@{k}"] = 0.0
        return out

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_block = (q_emb[start:end] @ db_emb.T).astype(np.float32, copy=True)
        for local_i in range(end - start):
            global_i = start + local_i
            true_other = gt_sets[global_i] - {global_i}
            if not true_other:
                continue
            q_star_count += 1
            row = sim_block[local_i]
            row[global_i] = -np.inf

            if max_k < n - 1:
                cand_idx = np.argpartition(-row, kth=max_k - 1)[:max_k]
                cand_order = np.argsort(-row[cand_idx], kind="mergesort")
                ranked = cand_idx[cand_order]
            else:
                ranked = np.argsort(-row, kind="mergesort")[:max_k]

            hits_full = np.array([1.0 if int(j) in true_other else 0.0 for j in ranked], dtype=np.float64)
            cum_hits = np.cumsum(hits_full)
            n_rel = len(true_other)

            for k in ks:
                k_eff = min(k, len(hits_full))
                hits_k = hits_full[:k_eff]
                cum_k = cum_hits[:k_eff]
                recall_sum[k] += float(cum_k[-1] / n_rel)
                prec_sum[k] += float(cum_k[-1] / k_eff)
                ranks = np.arange(1, k_eff + 1, dtype=np.float64)
                prec_at_m = cum_k / ranks
                ap = float(np.sum(prec_at_m * hits_k) / min(n_rel, k_eff))
                map_sum[k] += ap

    out = {"num_queries_with_matches": q_star_count}
    denom = max(1, q_star_count)
    for k in ks:
        out[f"recall@{k}"] = float(recall_sum[k] / denom)
        out[f"precision@{k}"] = float(prec_sum[k] / denom)
        out[f"map@{k}"] = float(map_sum[k] / denom)
    return out


def index_memory_mb(num_rows: int, embed_dim: int) -> float:
    """Compute float32 embedding index memory footprint in MiB."""
    return float((4 * num_rows * embed_dim) / (1024.0 * 1024.0))

