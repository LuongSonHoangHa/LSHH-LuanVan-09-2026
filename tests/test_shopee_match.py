"""Unit tests for shopee_match data split, retrieval, metrics, locking, and notebooks."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from shopee_match.config import MODEL_ORDER, SAVE_SECONDS, SEED, get_spec
from shopee_match.data.prepare import _allocate_counts, size_bucket, stratified_group_split
from shopee_match.engine.metrics import (
    build_group_sets,
    evaluate_at_threshold,
    evaluate_ranking,
    evaluate_threshold_sweep,
    index_memory_mb,
    select_best_threshold,
)
from shopee_match.engine.retrieval import (
    apply_alpha_qe,
    apply_dba,
    apply_postprocessing,
    fuse_weighted_concat,
    l2_normalize,
)
from shopee_match.utils.io import (
    clear_stale_lock,
    compute_fingerprint,
    progress,
    read_json,
    write_json,
    writer_lock,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestConfigAndPrepare(unittest.TestCase):
    def test_constants_and_models(self):
        self.assertEqual(SEED, 2000)
        self.assertEqual(SAVE_SECONDS, 600)
        self.assertEqual(len(MODEL_ORDER), 6)
        for key in MODEL_ORDER:
            spec = get_spec(key)
            self.assertEqual(spec.effective_batch, 64)

    def test_stratified_group_split_handles_rare_buckets_and_zero_leakage(self):
        rows = [{"posting_id": "0", "image": "a.jpg", "title": "t", "label_group": "g_single"}]
        idx = 1
        for g in range(50):
            sz = 2 if g < 25 else (3 if g < 40 else (4 if g < 48 else 12))
            for _ in range(sz):
                rows.append(
                    {
                        "posting_id": str(idx),
                        "image": f"{idx}.jpg",
                        "title": f"item {g}",
                        "label_group": f"g_{g}",
                    }
                )
                idx += 1

        tr, va, te, _ = stratified_group_split(rows, ratios=(0.70, 0.10, 0.20), seed=SEED)
        g_tr = {r["label_group"] for r in tr}
        g_va = {r["label_group"] for r in va}
        g_te = {r["label_group"] for r in te}
        self.assertTrue(g_tr.isdisjoint(g_va))
        self.assertTrue(g_tr.isdisjoint(g_te))
        self.assertTrue(g_va.isdisjoint(g_te))
        self.assertEqual(len(tr) + len(va) + len(te), len(rows))
        self.assertEqual(len(g_tr) + len(g_va) + len(g_te), 51)

        # Deterministic repeatability
        tr2, va2, te2, _ = stratified_group_split(rows, ratios=(0.70, 0.10, 0.20), seed=SEED)
        self.assertEqual([r["posting_id"] for r in tr], [r["posting_id"] for r in tr2])
        self.assertEqual([r["posting_id"] for r in va], [r["posting_id"] for r in va2])
        self.assertEqual([r["posting_id"] for r in te], [r["posting_id"] for r in te2])

    def test_allocate_counts_preserves_sum(self):
        for n in (3, 5, 10, 40, 191, 1738):
            a, b, c = _allocate_counts(n, (0.70, 0.10, 0.20))
            self.assertEqual(a + b + c, n)
            self.assertGreater(a, 0)
            self.assertGreater(b, 0)
            self.assertGreater(c, 0)

    def test_size_bucket(self):
        self.assertEqual(size_bucket(1), "1")
        self.assertEqual(size_bucket(2), "2")
        self.assertEqual(size_bucket(3), "3")
        self.assertEqual(size_bucket(5), "4-5")
        self.assertEqual(size_bucket(10), "6-10")
        self.assertEqual(size_bucket(11), "11+")


class TestRetrievalAndMetrics(unittest.TestCase):
    def test_weighted_concat_and_postprocessing(self):
        rng = np.random.default_rng(SEED)
        img = l2_normalize(rng.standard_normal((12, 16)))
        txt = l2_normalize(rng.standard_normal((12, 16)))
        fused = fuse_weighted_concat(img, txt, alpha=0.5)
        self.assertEqual(fused.shape, (12, 32))
        np.testing.assert_allclose(np.linalg.norm(fused, axis=1), 1.0, atol=1e-5)

        q_aqe, db_dba = apply_postprocessing(fused, dba_k=3, qe_k=3, alpha=3.0)
        np.testing.assert_allclose(np.linalg.norm(db_dba, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(q_aqe, axis=1), 1.0, atol=1e-5)

        # Outlier near tight cluster moves closer to cluster center after DBA
        c0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        c1 = np.array([0.85, 0.52678, 0.0, 0.0], dtype=np.float32)
        emb = l2_normalize(np.stack([c0, c0, c1, [0.0, 0.0, 1.0, 0.0]]))
        dba = apply_dba(emb, k=2, alpha=3.0)
        self.assertGreater(float(dba[2] @ dba[0]), float(emb[2] @ emb[0]))

    def test_exact_matching_and_ranking_metrics(self):
        # 4 samples: groups [A, A, B, C] (C is singleton); row 2 has sim 0.60 with row 0
        emb = l2_normalize(
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.98, 0.199, 0.0],
                    [0.60, 0.80, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
        )
        groups = ["A", "A", "B", "C"]
        gt = build_group_sets(groups)
        self.assertEqual(gt, [{0, 1}, {0, 1}, {2}, {3}])

        res = evaluate_at_threshold(emb, emb, groups, tau=0.90, top_k=50)
        self.assertAlmostEqual(res["mean_f1"], 1.0, places=6)
        self.assertAlmostEqual(res["mean_precision"], 1.0, places=6)
        self.assertAlmostEqual(res["mean_recall"], 1.0, places=6)

        sweep = evaluate_threshold_sweep(emb, emb, groups, thresholds=[0.50, 0.90], top_k=50)
        self.assertLess(sweep[0]["mean_f1"], 1.0)
        best = select_best_threshold(sweep)
        self.assertEqual(best["threshold"], 0.90)

        rank = evaluate_ranking(emb, emb, groups, ks=(1, 5))
        self.assertEqual(rank["num_queries_with_matches"], 2)  # only rows 0 and 1 have >0 other matches
        self.assertAlmostEqual(rank["recall@1"], 1.0, places=6)
        self.assertAlmostEqual(rank["precision@1"], 1.0, places=6)
        self.assertAlmostEqual(rank["map@1"], 1.0, places=6)
        self.assertAlmostEqual(rank["recall@5"], 1.0, places=6)
        self.assertAlmostEqual(index_memory_mb(1024, 512), 2.0, places=6)


class TestIOAndLocks(unittest.TestCase):
    def test_fingerprint_and_writer_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            splits_a = root / "a" / "splits"
            splits_b = root / "b" / "splits"
            for sp in (splits_a, splits_b):
                sp.mkdir(parents=True)
                for fn in ("train.csv", "val.csv", "test_en.csv", "test_vi.csv"):
                    (sp / fn).write_text("posting_id,label_group\n1,10\n", encoding="utf-8")
                write_json(sp / "label_map.json", {"10": 0})

            spec = get_spec("e5_large")
            self.assertEqual(compute_fingerprint(splits_a, spec), compute_fingerprint(splits_b, spec))
            (splits_b / "val.csv").write_text("posting_id,label_group\n1,11\n", encoding="utf-8")
            self.assertNotEqual(compute_fingerprint(splits_a, spec), compute_fingerprint(splits_b, spec))

            model_root = root / "res" / "E5-Large"
            progress(model_root, stage="training", epoch=1)
            self.assertEqual(read_json(model_root / "progress.json")["stage"], "training")

            with writer_lock(model_root):
                self.assertTrue((model_root / "ACTIVE_RUN").is_dir())
                with self.assertRaises(RuntimeError):
                    with writer_lock(model_root):
                        pass
            self.assertFalse((model_root / "ACTIVE_RUN").exists())

            (model_root / "ACTIVE_RUN").mkdir(parents=True)
            self.assertTrue(clear_stale_lock(model_root))
            self.assertFalse((model_root / "ACTIVE_RUN").exists())


class TestTorchOptional(unittest.TestCase):
    def test_step_batch_partition_never_has_size_one(self):
        try:
            from shopee_match.engine.trainer import build_epoch_step_batches
            from shopee_match.models.arcface import ArcMarginProduct
            from shopee_match.models.early_concat import EarlyConcatArcFaceModel
            from shopee_match.models.layers import load_trainable_state_dict, trainable_state_dict
            import torch
        except ImportError:
            self.skipTest("torch not installed in local env")

        for n in (65, 97, 129, 7805):
            steps = build_epoch_step_batches(n, effective_batch=64, micro_batch=32, epoch=0)
            flat = [mb for step in steps for mb in step]
            self.assertTrue(all(len(mb) >= 2 for mb in flat))
            self.assertEqual(sorted(i for mb in flat for i in mb), list(range(n)))

        spec = get_spec("early_concat")
        model = EarlyConcatArcFaceModel(spec, num_classes=10)
        x = torch.randn(4, 1024)
        y = torch.tensor([0, 1, 2, 3])
        logits, emb = model({"features": x}, y)
        self.assertEqual(logits.shape, (4, 10))
        self.assertEqual(emb.shape, (4, 512))
        state = trainable_state_dict(model)
        load_trainable_state_dict(model, state)
        _ = ArcMarginProduct(512, 10)


class TestNotebooksSyntax(unittest.TestCase):
    def test_notebooks_parse_cleanly(self):
        nb_dir = REPO_ROOT / "notebooks"
        if not nb_dir.exists():
            self.skipTest("notebooks not generated yet")
        nbs = sorted(nb_dir.glob("*.ipynb"))
        self.assertEqual(len(nbs), 8)
        for nb_path in nbs:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertIn("cells", nb)
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")


if __name__ == "__main__":
    unittest.main()
