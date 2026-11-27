"""Visualization utilities for training curves, threshold sweeps, and model comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def save_learning_curves(history: List[Dict[str, Any]], path: Path, title: str = "") -> None:
    """Plot training loss/accuracy and validation retrieval metrics over epochs."""
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

    ax = axes[0, 0]
    ax.plot(epochs, [r["train_loss"] for r in history], "o-", color="#1f6f78", label="train_loss")
    ax.set(title="ArcFace Training Loss", xlabel="Epoch", ylabel="Loss")
    ax.grid(alpha=0.2)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs, [r["val_mean_f1"] for r in history], "o-", color="#d97724", label="val Mean F1")
    best_idx = max(range(len(history)), key=lambda i: (history[i]["val_mean_f1"], history[i]["val_map_at_10"]))
    ax.scatter(
        [history[best_idx]["epoch"]],
        [history[best_idx]["val_mean_f1"]],
        marker="*",
        s=180,
        color="#c0392b",
        zorder=5,
        label=f"best (ep {history[best_idx]['epoch']})",
    )
    ax.set(title="Validation Mean F1", xlabel="Epoch", ylabel="Mean F1")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.2)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(epochs, [r["val_precision"] for r in history], "o-", color="#2980b9", label="val Precision")
    ax.plot(epochs, [r["val_recall"] for r in history], "s--", color="#27ae60", label="val Recall")
    ax.set(title="Validation Precision & Recall @ best tau", xlabel="Epoch", ylabel="Score")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.2)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(epochs, [r["val_recall_at_1"] for r in history], "o-", color="#8e44ad", label="val Recall@1")
    ax.plot(epochs, [r["val_map_at_10"] for r in history], "s--", color="#16a085", label="val mAP@10")
    ax.set(title="Validation Ranking Metrics", xlabel="Epoch", ylabel="Score")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.2)
    ax.legend()

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_threshold_curve(sweep_rows: List[Dict[str, Any]], best_tau: float, path: Path, title: str = "") -> None:
    """Plot Mean F1, Precision, and Recall across cosine similarity thresholds."""
    if not sweep_rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    taus = [r["threshold"] for r in sweep_rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(taus, [r["mean_f1"] for r in sweep_rows], "o-", lw=2, color="#d97724", label="Mean F1")
    ax.plot(taus, [r["mean_precision"] for r in sweep_rows], "--", color="#2980b9", label="Precision")
    ax.plot(taus, [r["mean_recall"] for r in sweep_rows], ":", color="#27ae60", label="Recall")
    ax.axvline(best_tau, color="#c0392b", linestyle="-.", label=f"tau* = {best_tau:.2f}")
    ax.set(xlabel="Cosine Threshold (tau)", ylabel="Score", ylim=(0.0, 1.0), title=title or "Validation Threshold Sweep")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_comparison_chart(rows: List[Dict[str, Any]], path: Path) -> None:
    """Plot Mean F1 comparison across models on test_en and test_vi (raw vs DBA+AQE)."""
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [r["model_dir"] for r in rows]
    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - 1.5 * w, [r["en_raw_f1"] for r in rows], w, label="test_en (Raw)", color="#5b8db8")
    ax.bar(x - 0.5 * w, [r["en_post_f1"] for r in rows], w, label="test_en (DBA+AQE)", color="#1f4e78")
    ax.bar(x + 0.5 * w, [r["vi_raw_f1"] for r in rows], w, label="test_vi (Raw)", color="#e39c5d")
    ax.bar(x + 1.5 * w, [r["vi_post_f1"] for r in rows], w, label="test_vi (DBA+AQE)", color="#c05a11")
    ax.set(xticks=x, xticklabels=labels, ylabel="Mean F1", ylim=(0.0, 1.0), title="Test Mean F1 Comparison (All 6 Models)")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

