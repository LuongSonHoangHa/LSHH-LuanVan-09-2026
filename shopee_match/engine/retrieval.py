"""Vector normalization, weighted late fusion, DBA, and Alpha Query Expansion."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of a 2D float32 matrix."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def fuse_weighted_concat(img_emb: np.ndarray, txt_emb: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Weighted concatenation of two L2-normalized embedding matrices into unit vectors."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    w_img = math.sqrt(alpha)
    w_txt = math.sqrt(1.0 - alpha)
    img_n = l2_normalize(img_emb) * w_img
    txt_n = l2_normalize(txt_emb) * w_txt
    return l2_normalize(np.concatenate([img_n, txt_n], axis=1))


def apply_dba(
    emb: np.ndarray,
    k: int = 5,
    alpha: float = 3.0,
    chunk_size: int = 512,
) -> np.ndarray:
    """Database-side Augmentation (DBA) weighted by sim^alpha over top-k neighbors."""
    emb = l2_normalize(emb)
    n = len(emb)
    if n == 0:
        return emb
    k_eff = min(k, n)
    out = np.empty_like(emb)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = emb[start:end] @ emb.T
        idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(end - start)[:, None]
        top_sim = np.maximum(sim[rows, idx], 0.0)
        weights = np.power(top_sim, alpha)[:, :, None]
        neighbors = emb[idx]
        out[start:end] = np.sum(weights * neighbors, axis=1)
    return l2_normalize(out)


def apply_alpha_qe(
    emb_dba: np.ndarray,
    k: int = 5,
    alpha: float = 3.0,
    chunk_size: int = 512,
) -> np.ndarray:
    """Alpha Query Expansion (alpha-QE) over DBA-smoothed database vectors."""
    emb_dba = l2_normalize(emb_dba)
    n = len(emb_dba)
    if n == 0:
        return emb_dba
    k_eff = min(k, n)
    out = np.empty_like(emb_dba)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = emb_dba[start:end] @ emb_dba.T
        idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(end - start)[:, None]
        top_sim = np.maximum(sim[rows, idx], 0.0)
        weights = np.power(top_sim, alpha)[:, :, None]
        neighbors = emb_dba[idx]
        out[start:end] = emb_dba[start:end] + np.sum(weights * neighbors, axis=1)
    return l2_normalize(out)


def apply_postprocessing(
    emb: np.ndarray,
    dba_k: int = 5,
    qe_k: int = 5,
    alpha: float = 3.0,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run DBA followed by alpha-QE; returns (query_aqe, db_dba)."""
    db_dba = apply_dba(emb, k=dba_k, alpha=alpha, chunk_size=chunk_size)
    q_aqe = apply_alpha_qe(db_dba, k=qe_k, alpha=alpha, chunk_size=chunk_size)
    return q_aqe, db_dba

