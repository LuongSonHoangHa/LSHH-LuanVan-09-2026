"""Validation-locked test evaluation on test_en and test_vi separately, generating thesis Tables 4.3-4.8."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from shopee_match.config import (
    DBA_K,
    MODEL_ORDER,
    POST_ALPHA,
    QE_K,
    RANKING_KS,
    THRESHOLDS,
    TOP_K_MATCHES,
    RuntimePaths,
    get_spec,
)
from shopee_match.data.datasets import load_split_rows
from shopee_match.engine.embed import ensure_split_embeddings, load_cached_embedding
from shopee_match.engine.metrics import (
    evaluate_at_threshold,
    evaluate_ranking,
    evaluate_threshold_sweep,
    index_memory_mb,
    select_best_threshold,
)
from shopee_match.engine.retrieval import apply_postprocessing
from shopee_match.utils.io import compute_fingerprint, progress, read_json, write_json, writer_lock
from shopee_match.utils.plots import save_comparison_chart, save_threshold_curve


def _write_dict_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _eval_split(
    emb: np.ndarray,
    label_groups: Sequence[str],
    tau_raw: float,
    tau_post: float,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw_match = evaluate_at_threshold(emb, emb, label_groups, tau=tau_raw, top_k=TOP_K_MATCHES)
    raw_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(emb))
    raw_rank = evaluate_ranking(emb, emb, label_groups, ks=RANKING_KS)

    t1 = time.perf_counter()
    q_aqe, db_dba = apply_postprocessing(emb, dba_k=DBA_K, qe_k=QE_K, alpha=POST_ALPHA)
    post_match = evaluate_at_threshold(q_aqe, db_dba, label_groups, tau=tau_post, top_k=TOP_K_MATCHES)
    post_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, len(emb))
    post_rank = evaluate_ranking(q_aqe, db_dba, label_groups, ks=RANKING_KS)

    return {
        "n_rows": len(emb),
        "n_groups": len(set(label_groups)),
        "embed_dim": int(emb.shape[1]),
        "index_mb": round(index_memory_mb(len(emb), emb.shape[1]), 4),
        "raw": {
            "tau": tau_raw,
            "matching": raw_match,
            "ranking": raw_rank,
            "retrieval_ms_per_query": round(raw_ms, 4),
        },
        "post_dba_aqe": {
            "tau": tau_post,
            "matching": post_match,
            "ranking": post_rank,
            "retrieval_ms_per_query": round(post_ms, 4),
        },
    }


def evaluate_model(model_key: str, paths: RuntimePaths) -> Dict[str, Any]:
    """Freeze tau* on val (raw & DBA+AQE) and evaluate once on test_en and test_vi separately."""
    spec = get_spec(model_key)
    splits_dir = paths.splits_dir
    fp = compute_fingerprint(splits_dir, spec)
    model_root = paths.model_root(model_key)
    run_dir = model_root / "run"

    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise RuntimeError(f"Test locked: {spec.dir_name} has not completed validation/training ({result_path} missing).")
    train_res = read_json(result_path)
    if train_res.get("fingerprint") != fp:
        raise RuntimeError(f"Fingerprint mismatch for {spec.dir_name}; refuse to evaluate mismatched split/config.")

    ensure_split_embeddings(model_key, ("val", "test_en", "test_vi"), paths, force=False)

    val_rows = load_split_rows(splits_dir / "val.csv")
    en_rows = load_split_rows(splits_dir / "test_en.csv")
    vi_rows = load_split_rows(splits_dir / "test_vi.csv")

    val_emb = load_cached_embedding(paths, model_key, "val")
    en_emb = load_cached_embedding(paths, model_key, "test_en")
    vi_emb = load_cached_embedding(paths, model_key, "test_vi")

    val_groups = [r["label_group"] for r in val_rows]
    en_groups = [r["label_group"] for r in en_rows]
    vi_groups = [r["label_group"] for r in vi_rows]

    with writer_lock(model_root):
        progress(model_root, stage="evaluating", model=spec.key)
        # 1. Pick tau_raw* and tau_post* strictly on validation
        sweep_raw = evaluate_threshold_sweep(val_emb, val_emb, val_groups, THRESHOLDS, top_k=TOP_K_MATCHES)
        best_raw = select_best_threshold(sweep_raw)
        tau_raw = float(best_raw["threshold"])

        val_q_aqe, val_db_dba = apply_postprocessing(val_emb, dba_k=DBA_K, qe_k=QE_K, alpha=POST_ALPHA)
        sweep_post = evaluate_threshold_sweep(val_q_aqe, val_db_dba, val_groups, THRESHOLDS, top_k=TOP_K_MATCHES)
        best_post = select_best_threshold(sweep_post)
        tau_post = float(best_post["threshold"])

        _write_dict_csv(sweep_raw, run_dir / "val_threshold_sweep_raw.csv")
        _write_dict_csv(sweep_post, run_dir / "val_threshold_sweep_post.csv")
        save_threshold_curve(sweep_raw, tau_raw, run_dir / "val_threshold_sweep_raw.png", f"{spec.display_name} — Val Raw")
        save_threshold_curve(sweep_post, tau_post, run_dir / "val_threshold_sweep_post.png", f"{spec.display_name} — Val DBA+AQE")

        # 2. Evaluate test_en and test_vi separately with frozen thresholds
        en_eval = _eval_split(en_emb, en_groups, tau_raw=tau_raw, tau_post=tau_post)
        vi_eval = _eval_split(vi_emb, vi_groups, tau_raw=tau_raw, tau_post=tau_post)

        timings_file = run_dir / "embeddings" / "timings.json"
        timings = read_json(timings_file) if timings_file.exists() else {}

        test_result = {
            "model": spec.key,
            "dir_name": spec.dir_name,
            "display_name": spec.display_name,
            "fingerprint": fp,
            "best_epoch": train_res.get("best_epoch"),
            "best_alpha": train_res.get("best_alpha"),
            "val_selection": {
                "tau_raw": tau_raw,
                "val_raw_f1": float(best_raw["mean_f1"]),
                "tau_post": tau_post,
                "val_post_f1": float(best_post["mean_f1"]),
            },
            "encode_ms_per_sample": {
                "test_en": round(float(timings.get("test_en", 0.0)), 4),
                "test_vi": round(float(timings.get("test_vi", 0.0)), 4),
            },
            "test_en": en_eval,
            "test_vi": vi_eval,
        }
        write_json(run_dir / "test_result.json", test_result)
        progress(
            model_root,
            stage="complete",
            model=spec.key,
            en_raw_f1=round(en_eval["raw"]["matching"]["mean_f1"], 4),
            en_post_f1=round(en_eval["post_dba_aqe"]["matching"]["mean_f1"], 4),
            vi_raw_f1=round(vi_eval["raw"]["matching"]["mean_f1"], 4),
            vi_post_f1=round(vi_eval["post_dba_aqe"]["matching"]["mean_f1"], 4),
        )
        print(
            f"[{spec.dir_name}] TEST EN: raw F1={en_eval['raw']['matching']['mean_f1']:.4f}, "
            f"post F1={en_eval['post_dba_aqe']['matching']['mean_f1']:.4f} | "
            f"TEST VI: raw F1={vi_eval['raw']['matching']['mean_f1']:.4f}, "
            f"post F1={vi_eval['post_dba_aqe']['matching']['mean_f1']:.4f}",
            flush=True,
        )
        return test_result


def _build_pair_ablation_rows(
    by_model: Dict[str, Dict[str, Any]],
    keys: Tuple[str, ...],
    baseline_key: str,
) -> List[Dict[str, Any]]:
    """Build two-row ablation comparison rows against a baseline model."""
    base = by_model.get(baseline_key)
    base_en_post = base["test_en"]["post_dba_aqe"]["matching"]["mean_f1"] if base else 0.0
    base_vi_post = base["test_vi"]["post_dba_aqe"]["matching"]["mean_f1"] if base else 0.0
    rows: List[Dict[str, Any]] = []
    for k in keys:
        r = by_model.get(k)
        if r is None:
            continue
        en_raw_f1 = r["test_en"]["raw"]["matching"]["mean_f1"]
        en_post_f1 = r["test_en"]["post_dba_aqe"]["matching"]["mean_f1"]
        vi_raw_f1 = r["test_vi"]["raw"]["matching"]["mean_f1"]
        vi_post_f1 = r["test_vi"]["post_dba_aqe"]["matching"]["mean_f1"]
        rows.append(
            {
                "model": r["model"],
                "display_name": r["display_name"],
                "dim": r["test_en"]["embed_dim"],
                "best_alpha": r.get("best_alpha"),
                "best_epoch": r.get("best_epoch"),
                "en_raw_f1": round(en_raw_f1, 4),
                "en_post_f1": round(en_post_f1, 4),
                "en_delta_vs_base": round(en_post_f1 - base_en_post, 4),
                "vi_raw_f1": round(vi_raw_f1, 4),
                "vi_post_f1": round(vi_post_f1, 4),
                "vi_delta_vs_base": round(vi_post_f1 - base_vi_post, 4),
            }
        )
    return rows


def evaluate_all_models(paths: RuntimePaths) -> Dict[str, Any]:
    """Verify all 6 models finished validation, run separate test_en/test_vi evals, and emit thesis tables."""
    # Pre-flight: lock test until ALL 6 models have finished validation/training
    for key in MODEL_ORDER:
        spec = get_spec(key)
        res_file = paths.model_root(key) / "run" / "result.json"
        if not res_file.exists():
            raise RuntimeError(f"Evaluation locked: missing completed run for '{spec.dir_name}' ({res_file}).")

    all_results: List[Dict[str, Any]] = [evaluate_model(key, paths) for key in MODEL_ORDER]

    eval_dir = paths.results_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    table_4_3: List[Dict[str, Any]] = []
    table_4_4: List[Dict[str, Any]] = []
    table_4_7: List[Dict[str, Any]] = []
    table_4_8: List[Dict[str, Any]] = []
    chart_rows: List[Dict[str, Any]] = []

    for r in all_results:
        en_raw = r["test_en"]["raw"]
        en_post = r["test_en"]["post_dba_aqe"]
        vi_raw = r["test_vi"]["raw"]
        vi_post = r["test_vi"]["post_dba_aqe"]
        dim = r["test_en"]["embed_dim"]

        table_4_3.append(
            {
                "model": r["model"],
                "display_name": r["display_name"],
                "dim": dim,
                "tau_raw": r["val_selection"]["tau_raw"],
                "en_raw_precision": round(en_raw["matching"]["mean_precision"], 4),
                "en_raw_recall": round(en_raw["matching"]["mean_recall"], 4),
                "en_raw_f1": round(en_raw["matching"]["mean_f1"], 4),
                "vi_raw_precision": round(vi_raw["matching"]["mean_precision"], 4),
                "vi_raw_recall": round(vi_raw["matching"]["mean_recall"], 4),
                "vi_raw_f1": round(vi_raw["matching"]["mean_f1"], 4),
                "tau_post": r["val_selection"]["tau_post"],
                "en_post_precision": round(en_post["matching"]["mean_precision"], 4),
                "en_post_recall": round(en_post["matching"]["mean_recall"], 4),
                "en_post_f1": round(en_post["matching"]["mean_f1"], 4),
                "vi_post_precision": round(vi_post["matching"]["mean_precision"], 4),
                "vi_post_recall": round(vi_post["matching"]["mean_recall"], 4),
                "vi_post_f1": round(vi_post["matching"]["mean_f1"], 4),
            }
        )

        table_4_4.append(
            {
                "model": r["model"],
                "display_name": r["display_name"],
                "en_r1": round(en_post["ranking"]["recall@1"], 4),
                "en_r5": round(en_post["ranking"]["recall@5"], 4),
                "en_r10": round(en_post["ranking"]["recall@10"], 4),
                "en_r50": round(en_post["ranking"]["recall@50"], 4),
                "en_map10": round(en_post["ranking"]["map@10"], 4),
                "vi_r1": round(vi_post["ranking"]["recall@1"], 4),
                "vi_r5": round(vi_post["ranking"]["recall@5"], 4),
                "vi_r10": round(vi_post["ranking"]["recall@10"], 4),
                "vi_r50": round(vi_post["ranking"]["recall@50"], 4),
                "vi_map10": round(vi_post["ranking"]["map@10"], 4),
            }
        )

        table_4_7.append(
            {
                "model": r["model"],
                "display_name": r["display_name"],
                "en_raw_f1": round(en_raw["matching"]["mean_f1"], 4),
                "en_post_f1": round(en_post["matching"]["mean_f1"], 4),
                "en_delta_f1": round(en_post["matching"]["mean_f1"] - en_raw["matching"]["mean_f1"], 4),
                "vi_raw_f1": round(vi_raw["matching"]["mean_f1"], 4),
                "vi_post_f1": round(vi_post["matching"]["mean_f1"], 4),
                "vi_delta_f1": round(vi_post["matching"]["mean_f1"] - vi_raw["matching"]["mean_f1"], 4),
            }
        )

        table_4_8.append(
            {
                "model": r["model"],
                "display_name": r["display_name"],
                "dim": dim,
                "index_mb_test_en": r["test_en"]["index_mb"],
                "index_mb_test_vi": r["test_vi"]["index_mb"],
                "encode_ms_en": r["encode_ms_per_sample"]["test_en"],
                "encode_ms_vi": r["encode_ms_per_sample"]["test_vi"],
                "retrieval_ms_en": en_post["retrieval_ms_per_query"],
                "retrieval_ms_vi": vi_post["retrieval_ms_per_query"],
            }
        )

        chart_rows.append(
            {
                "model_dir": r["dir_name"],
                "en_raw_f1": en_raw["matching"]["mean_f1"],
                "en_post_f1": en_post["matching"]["mean_f1"],
                "vi_raw_f1": vi_raw["matching"]["mean_f1"],
                "vi_post_f1": vi_post["matching"]["mean_f1"],
            }
        )

    _write_dict_csv(table_4_3, eval_dir / "table_4_3_main_results.csv")
    _write_dict_csv(table_4_4, eval_dir / "table_4_4_ranking_metrics.csv")
    by_model = {r["model"]: r for r in all_results}
    table_4_5 = _build_pair_ablation_rows(by_model, ("late_fusion", "early_concat"), baseline_key="late_fusion")
    table_4_6 = _build_pair_ablation_rows(by_model, ("clip_frozen", "clip_finetune"), baseline_key="clip_frozen")
    _write_dict_csv(table_4_5, eval_dir / "table_4_5_fusion_ablation.csv")
    _write_dict_csv(table_4_6, eval_dir / "table_4_6_clip_ablation.csv")
    _write_dict_csv(table_4_7, eval_dir / "table_4_7_postproc_ablation.csv")
    _write_dict_csv(table_4_8, eval_dir / "table_4_8_system_cost.csv")
    save_comparison_chart(chart_rows, eval_dir / "test_comparison.png")

    summary = {"status": "complete", "models_evaluated": len(all_results), "results": all_results}
    write_json(eval_dir / "evaluation_summary.json", summary)
    print(f"\nAll 6 models evaluated. Summary CSVs saved to {eval_dir}", flush=True)
    return summary
