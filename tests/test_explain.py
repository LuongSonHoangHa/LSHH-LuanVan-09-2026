"""Unit tests for Grad-CAM (CNN & ViT), Word-level Text Occlusion, and modality-aware explainability."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from shopee_match.engine.explain import (
    compute_clip_pair_gradcam,
    compute_nfnet_pair_gradcam,
    compute_pair_text_occlusion,
    compute_single_text_occlusion,
    split_title_words,
)
from shopee_match.engine.factory import ModelBundle
from shopee_match.engine.inference import PairwiseInferenceEngine
from shopee_match.models.layers import EarlyConcatFusionMLP, GeM, ProjectionHead

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MiniBackbone(nn.Module):
    def __init__(self, out_ch: int = 8):
        super().__init__()
        self.conv = nn.Conv2d(3, out_ch, kernel_size=3, stride=2, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv(x))


class _MiniNFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _MiniBackbone(out_ch=8)
        self.gem = GeM(p=3.0, learnable=False)
        self.head = ProjectionHead(8, 16)

    def encode_batch(self, batch):
        return self.head(self.gem(self.backbone.forward_features(batch["image"])))


class _MiniEarlyConcat(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = EarlyConcatFusionMLP(in_dim=32, hidden_dim=32, embed_dim=16, dropout=0.0)

    def encode_batch(self, batch):
        return self.mlp(batch["features"])


class _MiniResBlock(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=2, batch_first=True)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        return x + attn_out


class _MiniViTVisual(nn.Module):
    def __init__(self, dim: int = 16, grid: int = 4):
        super().__init__()
        self.grid_size = (grid, grid)
        self.conv1 = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.class_embedding = nn.Parameter(torch.randn(1, 1, dim) * 0.1)
        self.transformer = SimpleNamespace(resblocks=nn.ModuleList([_MiniResBlock(dim), _MiniResBlock(dim)]))
        self.proj = nn.Parameter(torch.randn(dim, 16) * 0.2)

    def _embeds(self, x: torch.Tensor) -> torch.Tensor:
        f = self.conv1(x)  # [B, dim, grid, grid]
        toks = f.flatten(2).transpose(1, 2)  # [B, grid^2, dim]
        cls = self.class_embedding.expand(x.shape[0], -1, -1)
        return torch.cat([cls, toks], dim=1)

    def _pool(self, x: torch.Tensor):
        return x[:, 0], x[:, 1:]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._embeds(x)
        for blk in self.transformer.resblocks:
            h = blk(h)
        pooled, _ = self._pool(h)
        return pooled @ self.proj


class _MiniOpenCLIP(nn.Module):
    def __init__(self, with_mlp: bool = False):
        super().__init__()
        self.clip = nn.Module()
        self.clip.visual = _MiniViTVisual(dim=16, grid=4)
        self.clip.encode_image = self.clip.visual.forward
        self.clip.encode_text = self._encode_text_tokens
        self.fusion_mlp = (
            EarlyConcatFusionMLP(in_dim=32, hidden_dim=32, embed_dim=16, dropout=0.0)
            if with_mlp
            else None
        )

    @staticmethod
    def _encode_text_tokens(tokens: torch.Tensor) -> torch.Tensor:
        # Deterministic float embedding derived from token tensor
        return tokens.float()


class _KeywordTextModel(nn.Module):
    """Text encoder that puts strong signal on 'vinamilk' and '180ml' and ignores 'freeship'."""

    def encode_batch(self, batch):
        vecs = np.zeros((len(batch["texts"]), 16), dtype=np.float32)
        for i, txt in enumerate(batch["texts"]):
            low = txt.lower()
            vecs[i, 0] = 3.0 if "vinamilk" in low else 0.2
            vecs[i, 1] = 2.0 if "180ml" in low else 0.2
            vecs[i, 2] = 0.5  # base shared floor
            vecs[i, 3] = 0.05 if "freeship" in low else 0.05
        return torch.from_numpy(vecs)


def _dummy_transform(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im.resize((16, 16)), dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(arr)


def _dummy_clip_tokenizer(texts, context_length=77):
    del context_length
    vecs = np.zeros((len(texts), 16), dtype=np.float32)
    for i, txt in enumerate(texts):
        low = txt.lower()
        vecs[i, 0] = 3.0 if "vinamilk" in low else 0.2
        vecs[i, 1] = 2.0 if "180ml" in low else 0.2
        vecs[i, 2] = 0.5
    return torch.from_numpy(vecs)


class TestExplainability(unittest.TestCase):
    def test_split_title_words_caps_length(self):
        words = split_title_words("  a  b   c  ", max_words=2)
        self.assertEqual(words, ["a", "b"])

    def test_text_occlusion_highlights_shared_keywords_over_noise(self):
        def _enc(texts):
            out = np.zeros((len(texts), 4), dtype=np.float32)
            for i, t in enumerate(texts):
                low = t.lower()
                out[i, 0] = 4.0 if "vinamilk" in low else 0.1
                out[i, 1] = 2.0 if "180ml" in low else 0.1
                out[i, 2] = 0.5
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            return out / np.maximum(norms, 1e-12)

        res = compute_pair_text_occlusion(
            title_a="FREESHIP Vinamilk milk 180ml",
            title_b="Vinamilk fresh 180ml",
            encode_for_a_fn=_enc,
            encode_for_b_fn=_enc,
            model_key="e5_large",
            method_label="Test Occlusion",
        )
        by_word_a = {t.token: t for t in res.tokens_a}
        self.assertGreater(by_word_a["Vinamilk"].delta, by_word_a["FREESHIP"].delta)
        self.assertAlmostEqual(by_word_a["FREESHIP"].delta, 0.0, places=5)
        self.assertEqual(len(res.tokens_a), 4)
        self.assertEqual(len(res.tokens_b), 3)

        single = compute_single_text_occlusion("FREESHIP Vinamilk 180ml", _enc, "e5_large", "Test")
        by_s = {t.token: t for t in single.tokens}
        self.assertGreater(by_s["Vinamilk"].delta, by_s["FREESHIP"].delta)

    def test_nfnet_and_clip_gradcam_shapes_and_no_gem(self):
        torch.manual_seed(42)
        im_a = Image.new("RGB", (64, 64), color=(220, 40, 40))
        im_b = Image.new("RGB", (64, 64), color=(200, 50, 50))

        nf = _MiniNFNet().eval()
        gc_nf = compute_nfnet_pair_gradcam(nf, _dummy_transform, im_a, im_b, torch.device("cpu"), output_size=64)
        self.assertEqual(gc_nf.gradcam_a.size, (64, 64))
        self.assertEqual(gc_nf.gradcam_b.size, (64, 64))
        self.assertFalse(hasattr(gc_nf, "gem_map_a"))

        clip_m = _MiniOpenCLIP(with_mlp=True).eval()
        txt = np.ones(16, dtype=np.float32)
        gc_clip = compute_clip_pair_gradcam(
            clip_m,
            _dummy_transform,
            im_a,
            im_b,
            torch.device("cpu"),
            model_key="clip_finetune",
            txt_emb_a=txt,
            txt_emb_b=txt,
            output_size=64,
        )
        self.assertEqual(gc_clip.cam_a_raw.shape, (4, 4))
        self.assertEqual(gc_clip.gradcam_a.size, (64, 64))

    def test_modality_routing_across_all_6_models(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as td:
            engine = PairwiseInferenceEngine(results_root=Path(td), repo_root=REPO_ROOT, device="cpu")
            # Mark all checkpoints ready (models injected directly into bundles)
            for k in engine.checkpoints:
                engine.checkpoints[k] = Path(td) / f"{k}.pt"

            engine.bundles = {
                "e5_large": ModelBundle(
                    model=_KeywordTextModel().eval(),
                    collate_fn=lambda items: {"texts": [x["text"] for x in items]},
                ),
                "nfnet_f0": ModelBundle(model=_MiniNFNet().eval(), eval_transform=_dummy_transform),
                "early_concat": ModelBundle(model=_MiniEarlyConcat().eval()),
                "clip_frozen": ModelBundle(
                    model=_MiniOpenCLIP(with_mlp=False).eval(),
                    eval_transform=_dummy_transform,
                    tokenizer=_dummy_clip_tokenizer,
                ),
                "clip_finetune": ModelBundle(
                    model=_MiniOpenCLIP(with_mlp=True).eval(),
                    eval_transform=_dummy_transform,
                    tokenizer=_dummy_clip_tokenizer,
                ),
            }

            im_a = Image.new("RGB", (64, 64), color=(210, 40, 40))
            im_b = Image.new("RGB", (64, 64), color=(190, 60, 40))
            t_a = "FREESHIP Vinamilk milk 180ml"
            t_b = "Vinamilk fresh 180ml"

            # M1 (Text-only): Text Occlusion ONLY
            r1 = engine.explain_pair("e5_large", im_a, t_a, im_b, t_b, output_size=64)
            self.assertIsNone(r1.gradcam)
            self.assertIsNotNone(r1.text_occlusion)

            # M2 (Image-only): Grad-CAM ONLY
            r2 = engine.explain_pair("nfnet_f0", im_a, t_a, im_b, t_b, output_size=64)
            self.assertIsNotNone(r2.gradcam)
            self.assertIsNone(r2.text_occlusion)

            # M3, M4, M5, M6 (Multimodal): BOTH Grad-CAM AND Text Occlusion
            for key in ("late_fusion", "early_concat", "clip_frozen", "clip_finetune"):
                r = engine.explain_pair(key, im_a, t_a, im_b, t_b, output_size=64)
                self.assertIsNotNone(r.gradcam, f"{key} should have Grad-CAM")
                self.assertIsNotNone(r.text_occlusion, f"{key} should have Text Occlusion")


if __name__ == "__main__":
    unittest.main()
