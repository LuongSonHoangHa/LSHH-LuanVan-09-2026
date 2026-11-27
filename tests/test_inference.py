"""Unit tests for shopee_match.engine.inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from shopee_match.config import MODEL_ORDER, MODEL_SPECS
from shopee_match.engine.factory import ModelBundle
from shopee_match.engine.inference import (
    PairwiseInferenceEngine,
    _extract_state_and_num_classes,
    default_checkpoints_dir,
    discover_checkpoints,
    load_demo_samples,
    load_locked_eval_params,
)
from shopee_match.models.early_concat import EarlyConcatArcFaceModel
from shopee_match.models.layers import load_trainable_state_dict
from shopee_match.models.nfnet_image import NFNetArcFaceModel

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyTextModel(torch.nn.Module):
    def __init__(self, out_vecs: np.ndarray):
        super().__init__()
        self._out = torch.from_numpy(out_vecs.astype(np.float32))

    def encode_batch(self, batch):
        del batch
        return self._out


class _DummyImageModel(torch.nn.Module):
    def __init__(self, out_vecs: np.ndarray):
        super().__init__()
        self._out = torch.from_numpy(out_vecs.astype(np.float32))

    def encode_batch(self, batch):
        del batch
        return self._out


class _DummyEarlyConcatModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_features = None

    def encode_batch(self, batch):
        self.seen_features = batch["features"].detach().cpu().numpy()
        # Deterministic projection preserving identical vs orthogonal outputs cleanly
        return batch["features"][:, :512]


class _DummyClipFrozenModel(torch.nn.Module):
    def __init__(self, img_vecs: np.ndarray, txt_vecs: np.ndarray):
        super().__init__()
        self._img = torch.from_numpy(img_vecs.astype(np.float32))
        self._txt = torch.from_numpy(txt_vecs.astype(np.float32))

    def encode_towers(self, batch):
        del batch
        return self._img, self._txt


class _DummyClipFinetuneModel(torch.nn.Module):
    def __init__(self, out_vecs: np.ndarray):
        super().__init__()
        self._out = torch.from_numpy(out_vecs.astype(np.float32))

    def encode_batch(self, batch):
        del batch
        return self._out


class TestPairwiseInference(unittest.TestCase):
    def test_load_locked_eval_params_matches_evaluation_jsons(self):
        params = load_locked_eval_params(REPO_ROOT)
        self.assertAlmostEqual(params["e5_large"]["tau"], 0.50, places=6)
        self.assertAlmostEqual(params["nfnet_f0"]["tau"], 0.40, places=6)
        self.assertAlmostEqual(params["late_fusion"]["tau"], 0.40, places=6)
        self.assertAlmostEqual(params["late_fusion"]["alpha"], 0.40, places=6)
        self.assertAlmostEqual(params["early_concat"]["tau"], 0.35, places=6)
        self.assertAlmostEqual(params["clip_frozen"]["tau"], 0.75, places=6)
        self.assertAlmostEqual(params["clip_frozen"]["alpha"], 0.30, places=6)
        self.assertAlmostEqual(params["clip_finetune"]["tau"], 0.50, places=6)

    def test_discover_checkpoints_variants(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_e5 = root / "E5-Large" / "run" / "best.pt"
            p_nf = root / "NFNet-F0" / "best.pt"
            p_ec = root / "early-fusion" / "best.pt"
            p_cl = root / "exp_seed2000" / "CLIP" / "run" / "best.pt"
            for p in (p_e5, p_nf, p_ec, p_cl):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub")

            found = discover_checkpoints(root)
            self.assertEqual(found["e5_large"], p_e5)
            self.assertEqual(found["nfnet_f0"], p_nf)
            self.assertEqual(found["early_concat"], p_ec)
            self.assertEqual(found["clip_finetune"], p_cl)

    def test_load_demo_samples_from_processed_splits(self):
        samples = load_demo_samples(REPO_ROOT)
        self.assertEqual(len(samples), 4)
        self.assertEqual(sum(1 for s in samples if s.expected_same), 2)
        self.assertEqual(sum(1 for s in samples if not s.expected_same), 2)
        for s in samples:
            self.assertTrue(len(s.title_a) > 0)
            self.assertTrue(len(s.title_b) > 0)
            self.assertTrue(len(s.image_a_bytes) > 0)
            self.assertTrue(len(s.image_b_bytes) > 0)

    def test_compare_pair_mocked_thresholds_and_early_concat_order(self):
        with tempfile.TemporaryDirectory() as td:
            engine = PairwiseInferenceEngine(results_root=Path(td), repo_root=REPO_ROOT, device="cpu")

            # Construct known unit vectors:
            # txt: high cosine (~0.866) -> M1 >= 0.50 -> True
            txt_vecs = np.zeros((2, 512), dtype=np.float32)
            txt_vecs[0, 0] = 1.0
            txt_vecs[1, 0] = 0.866
            txt_vecs[1, 1] = np.sqrt(max(0.0, 1.0 - 0.866**2))

            # img: low cosine (0.10) -> M2 < 0.40 -> False
            img_vecs = np.zeros((2, 512), dtype=np.float32)
            img_vecs[0, 0] = 1.0
            img_vecs[1, 0] = 0.10
            img_vecs[1, 1] = np.sqrt(1.0 - 0.10**2)

            # late_fusion expected: alpha=0.40 -> 0.40*0.10 + 0.60*0.866 = 0.5596 >= 0.40 -> True
            # clip_frozen: alpha=0.30, c_img cos=0.50, c_txt cos=0.50 -> fused=0.50 < 0.75 -> False
            c_img = np.zeros((2, 512), dtype=np.float32)
            c_img[0, 0] = 1.0
            c_img[1, 0] = 0.50
            c_img[1, 1] = np.sqrt(1.0 - 0.50**2)

            # clip_finetune: boundary exact threshold cosine == 0.50 >= 0.50 -> True
            clip_ft = c_img.copy()

            early_model = _DummyEarlyConcatModel()

            seen_texts = []

            def _txt_collate(items):
                seen_texts.extend(x["text"] for x in items)
                return {"input_ids": torch.zeros((len(items), 4), dtype=torch.long), "attention_mask": torch.ones((len(items), 4), dtype=torch.long)}

            def _clip_collate(items):
                return {"image": torch.stack([x["image"] for x in items], dim=0), "text_tokens": torch.zeros((len(items), 4), dtype=torch.long)}

            engine.bundles = {
                "e5_large": ModelBundle(model=_DummyTextModel(txt_vecs), collate_fn=_txt_collate),
                "nfnet_f0": ModelBundle(model=_DummyImageModel(img_vecs), eval_transform=lambda im: torch.zeros((3, 224, 224))),
                "early_concat": ModelBundle(model=early_model),
                "clip_frozen": ModelBundle(
                    model=_DummyClipFrozenModel(c_img, c_img),
                    eval_transform=lambda im: torch.zeros((3, 224, 224)),
                    collate_fn=_clip_collate,
                ),
                "clip_finetune": ModelBundle(
                    model=_DummyClipFinetuneModel(clip_ft),
                    eval_transform=lambda im: torch.zeros((3, 224, 224)),
                    collate_fn=_clip_collate,
                ),
            }

            im_a = Image.new("RGB", (64, 64), color=(255, 0, 0))
            im_b = Image.new("RGB", (64, 64), color=(0, 0, 255))
            preds = engine.compare_pair(im_a, "Item Alpha", im_b, "Item Beta")
            by_key = {p.key: p for p in preds}

            self.assertEqual([p.key for p in preds], list(MODEL_ORDER))
            self.assertEqual(seen_texts, [MODEL_SPECS["e5_large"].text_prefix + "Item Alpha", MODEL_SPECS["e5_large"].text_prefix + "Item Beta"])

            self.assertTrue(by_key["e5_large"].is_same)
            self.assertAlmostEqual(by_key["e5_large"].cosine, 0.866, places=3)

            self.assertFalse(by_key["nfnet_f0"].is_same)
            self.assertAlmostEqual(by_key["nfnet_f0"].cosine, 0.10, places=3)

            expected_late = 0.40 * 0.10 + 0.60 * 0.866
            self.assertTrue(by_key["late_fusion"].is_same)
            self.assertAlmostEqual(by_key["late_fusion"].cosine, expected_late, places=4)

            # Verify [img_emb ; txt_emb] concatenation order passed to early_concat
            self.assertIsNotNone(early_model.seen_features)
            np.testing.assert_allclose(early_model.seen_features[:, :512], img_vecs, atol=1e-5)
            np.testing.assert_allclose(early_model.seen_features[:, 512:], txt_vecs, atol=1e-5)
            self.assertFalse(by_key["early_concat"].is_same)  # 0.10 < 0.35

            self.assertFalse(by_key["clip_frozen"].is_same)  # 0.50 < 0.75
            self.assertTrue(by_key["clip_finetune"].is_same)  # 0.50 >= 0.50

    def test_trained_models_dir_discovery_and_checkpoint_load(self):
        trained_dir = REPO_ROOT / "trained_models"
        self.assertTrue(trained_dir.is_dir())
        self.assertEqual(default_checkpoints_dir(REPO_ROOT), trained_dir)

        found = discover_checkpoints(trained_dir)
        self.assertEqual(found["e5_large"], trained_dir / "E5.pt")
        self.assertEqual(found["nfnet_f0"], trained_dir / "NFNet-f0.pt")
        self.assertEqual(found["early_concat"], trained_dir / "Earlyfusion.pt")
        self.assertEqual(found["clip_finetune"], trained_dir / "CLIP.pt")

        engine = PairwiseInferenceEngine(trained_dir, repo_root=REPO_ROOT, device="cpu")
        statuses = engine.get_model_statuses()
        self.assertEqual(len(statuses), 6)
        self.assertTrue(all(st.ready for st in statuses), [st for st in statuses if not st.ready])

        ec_state, ec_cls = _extract_state_and_num_classes(found["early_concat"])
        ec_model = EarlyConcatArcFaceModel(MODEL_SPECS["early_concat"], num_classes=ec_cls, in_dim=1024)
        load_trainable_state_dict(ec_model, ec_state, skip_prefixes=("arc_head.",))

        nf_state, nf_cls = _extract_state_and_num_classes(found["nfnet_f0"])
        nf_model = NFNetArcFaceModel(MODEL_SPECS["nfnet_f0"], num_classes=nf_cls, pretrained=False)
        load_trainable_state_dict(nf_model, nf_state, skip_prefixes=("arc_head.",))


if __name__ == "__main__":
    unittest.main()
