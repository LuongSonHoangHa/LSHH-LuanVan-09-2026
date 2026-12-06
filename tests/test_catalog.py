"""Unit tests for the SQLite local catalog store and single/batch item encoding."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from shopee_match.engine.catalog import SQLiteCatalogStore, index_missing_products
from shopee_match.engine.factory import ModelBundle
from shopee_match.engine.inference import PairwiseInferenceEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = REPO_ROOT / "data" / "processed" / "splits"
IMAGES_ZIP = REPO_ROOT / "data" / "processed" / "images.zip"


class _DynamicDummyTextModel(torch.nn.Module):
    def encode_batch(self, batch):
        bsz = len(batch["texts"])
        vecs = np.zeros((bsz, 512), dtype=np.float32)
        for i, txt in enumerate(batch["texts"]):
            if "vinamilk" in txt.lower():
                vecs[i, 0] = 1.0
            else:
                vecs[i, 1] = 1.0
        return torch.from_numpy(vecs)


class _DynamicDummyImageModel(torch.nn.Module):
    def encode_batch(self, batch):
        bsz = batch["image"].shape[0]
        vecs = np.zeros((bsz, 512), dtype=np.float32)
        for i in range(bsz):
            mean_r = float(batch["image"][i, 0].mean().item())
            if mean_r > 0.5:
                vecs[i, 0] = 1.0
            else:
                vecs[i, 1] = 1.0
        return torch.from_numpy(vecs)


class _DynamicDummyEarlyConcatModel(torch.nn.Module):
    def encode_batch(self, batch):
        return batch["features"][:, :512]


def _make_dummy_engine(repo_root: Path) -> PairwiseInferenceEngine:
    engine = PairwiseInferenceEngine(
        results_root=repo_root / "trained_models",
        pretrained_dir=repo_root / "pretrained",
        repo_root=repo_root,
        device="cpu",
    )
    engine.bundles["e5_large"] = ModelBundle(
        model=_DynamicDummyTextModel(),
        collate_fn=lambda items: {"texts": [x["text"] for x in items]},
    )
    engine.bundles["nfnet_f0"] = ModelBundle(
        model=_DynamicDummyImageModel(),
        eval_transform=lambda im: torch.from_numpy(np.asarray(im.resize((8, 8)), dtype=np.float32).transpose(2, 0, 1) / 255.0),
    )
    engine.bundles["early_concat"] = ModelBundle(model=_DynamicDummyEarlyConcatModel())
    return engine


class TestSQLiteCatalog(unittest.TestCase):
    def test_seed_search_new_group_and_incremental_match(self):
        with tempfile.TemporaryDirectory() as td:
            store = SQLiteCatalogStore(Path(td) / "catalog_db")

            # Seed 10 rows from test_vi.csv
            n = store.seed_from_splits(SPLITS_DIR, IMAGES_ZIP, dataset_choice="test_vi", limit=10)
            self.assertEqual(n, 10)
            stats = store.get_stats(model_key="late_fusion")
            self.assertEqual(stats.total_products, 10)
            self.assertEqual(stats.indexed_for_model, 0)

            # Store orthogonal embeddings for seeded items (along axis 0..9)
            prods = store.get_missing_embedding_products("late_fusion")
            self.assertEqual(len(prods), 10)
            mat = np.zeros((10, 16), dtype=np.float32)
            for i in range(10):
                mat[i, i] = 1.0
            store.upsert_embeddings("late_fusion", [p.id for p in prods], mat)
            self.assertEqual(store.get_stats("late_fusion").indexed_for_model, 10)

            # 1. Query matching product 0 (high similarity >= tau)
            q_match = np.zeros(16, dtype=np.float32)
            q_match[0] = 0.95
            q_match[1] = 0.05
            res_match = store.search(q_match, model_key="late_fusion", tau=0.40, top_k=3)
            self.assertTrue(res_match.matched)
            self.assertEqual(res_match.assigned_group, prods[0].label_group)
            self.assertGreaterEqual(res_match.best_cosine, 0.90)
            self.assertEqual(len(res_match.top_matches), 3)

            # 2. Query novel product (orthogonal axis 15 -> score = 0 < tau -> creates NEW_GRP_0001)
            q_new = np.zeros(16, dtype=np.float32)
            q_new[15] = 1.0
            res_new = store.search(q_new, model_key="late_fusion", tau=0.40, top_k=3)
            self.assertFalse(res_new.matched)
            self.assertEqual(res_new.assigned_group, "NEW_GRP_0001")

            # Save the novel product into SQLite
            red_img = Image.new("RGB", (32, 32), color=(220, 30, 30))
            added = store.add_uploaded_product(
                title="San pham moi tinh Vinamilk",
                image=red_img,
                label_group=res_new.assigned_group,
                embeddings_by_model={"late_fusion": q_new},
            )
            self.assertEqual(added.image_kind, "file")
            self.assertEqual(added.label_group, "NEW_GRP_0001")
            self.assertTrue((store.uploads_dir / f"{added.posting_id}.jpg").is_file())
            self.assertEqual(store.get_stats("late_fusion").total_products, 11)

            # 3. Re-querying a near-duplicate of the newly added product should match NEW_GRP_0001!
            q_new_dup = np.zeros(16, dtype=np.float32)
            q_new_dup[15] = 0.98
            q_new_dup[14] = 0.20
            res_dup = store.search(q_new_dup, model_key="late_fusion", tau=0.40, top_k=3)
            self.assertTrue(res_dup.matched)
            self.assertEqual(res_dup.assigned_group, "NEW_GRP_0001")
            self.assertEqual(len(res_dup.group_members), 1)
            self.assertEqual(res_dup.group_members[0].posting_id, added.posting_id)

            # 4. Delete selected products removes DB row, embeddings, and uploaded image file
            n_del = store.delete_products([added.id, prods[0].id])
            self.assertEqual(n_del, 2)
            self.assertFalse((store.uploads_dir / f"{added.posting_id}.jpg").is_file())
            self.assertEqual(store.get_stats("late_fusion").total_products, 9)
            self.assertEqual(store.get_stats("late_fusion").indexed_for_model, 9)

            # 5. Clear database empties products, embeddings, and metadata
            store.clear_all()
            empty_stats = store.get_stats("late_fusion")
            self.assertEqual(empty_stats.total_products, 0)
            self.assertEqual(empty_stats.total_groups, 0)
            self.assertEqual(empty_stats.indexed_for_model, 0)

    def test_encode_single_and_index_missing_with_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            store = SQLiteCatalogStore(Path(td) / "catalog_db")
            store.seed_from_splits(SPLITS_DIR, IMAGES_ZIP, dataset_choice="test_vi", limit=6)
            engine = _make_dummy_engine(REPO_ROOT)

            # Indexing late_fusion also caches e5_large and nfnet_f0 in SQLite
            n_idx = index_missing_products(engine, store, "late_fusion", IMAGES_ZIP, batch_size=4)
            self.assertEqual(n_idx, 6)
            self.assertEqual(store.get_stats("late_fusion").indexed_for_model, 6)
            self.assertEqual(store.get_stats("e5_large").indexed_for_model, 6)
            self.assertEqual(store.get_stats("nfnet_f0").indexed_for_model, 6)

            # Indexing early_concat reuses cached E5 + NFNet vectors directly from SQLite
            n_ec = index_missing_products(engine, store, "early_concat", IMAGES_ZIP, batch_size=4)
            self.assertEqual(n_ec, 6)
            self.assertEqual(store.get_stats("early_concat").indexed_for_model, 6)

            # Single-item encoding returns 1D unit vectors
            vecs, ms = engine.encode_single(
                image=Image.new("RGB", (32, 32), color=(240, 20, 20)),
                title="Sua tuoi Vinamilk 180ml",
                model_key="late_fusion",
            )
            self.assertGreaterEqual(ms, 0.0)
            self.assertEqual(vecs["late_fusion"].shape, (1024,))
            self.assertEqual(vecs["e5_large"].shape, (512,))
            self.assertEqual(vecs["nfnet_f0"].shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(vecs["late_fusion"])), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
