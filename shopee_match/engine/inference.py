"""Pairwise Base-embedding inference engine and helpers for local Streamlit deployment."""

from __future__ import annotations

import csv
import io
import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from shopee_match.config import MODEL_ORDER, MODEL_SPECS, RuntimePaths
from shopee_match.engine.explain import (
    PairExplanationResult,
    PairGradCAMResult,
    SingleExplanationResult,
    SingleGradCAMResult,
    compute_clip_pair_gradcam,
    compute_clip_single_gradcam,
    compute_nfnet_pair_gradcam,
    compute_nfnet_single_gradcam,
    compute_pair_text_occlusion,
    compute_single_text_occlusion,
)
from shopee_match.engine.factory import build_model_bundle, resolve_device
from shopee_match.engine.retrieval import fuse_weighted_concat, l2_normalize
from shopee_match.models.layers import load_trainable_state_dict, move_batch_to_device
from shopee_match.utils.io import read_json

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_META: Tuple[Dict[str, Any], ...] = (
    {
        "code": "M1",
        "key": "e5_large",
        "name": "E5-Large + ArcFace",
        "modality": "Text",
        "required_checkpoints": ("e5_large",),
        "checkpoint_note": "Requires E5-Large/best.pt",
    },
    {
        "code": "M2",
        "key": "nfnet_f0",
        "name": "NFNet-F0 + GeM + ArcFace",
        "modality": "Image",
        "required_checkpoints": ("nfnet_f0",),
        "checkpoint_note": "Requires NFNet-F0/best.pt",
    },
    {
        "code": "M3",
        "key": "late_fusion",
        "name": "NFNet-F0 + E5 (Late Fusion)",
        "modality": "Multimodal",
        "required_checkpoints": ("e5_large", "nfnet_f0"),
        "checkpoint_note": "No own best.pt (reuses M1 + M2)",
    },
    {
        "code": "M4",
        "key": "early_concat",
        "name": "NFNet-F0 + E5 (Early Concat MLP)",
        "modality": "Multimodal",
        "required_checkpoints": ("e5_large", "nfnet_f0", "early_concat"),
        "checkpoint_note": "Requires M1, M2, and EarlyConcat/best.pt",
    },
    {
        "code": "M5",
        "key": "clip_frozen",
        "name": "OpenCLIP Frozen (ViT-B/32 + XLM-R)",
        "modality": "Multimodal",
        "required_checkpoints": (),
        "checkpoint_note": "No own best.pt (pretrained OpenCLIP)",
    },
    {
        "code": "M6",
        "key": "clip_finetune",
        "name": "OpenCLIP Fine-tuned + ArcFace",
        "modality": "Multimodal",
        "required_checkpoints": ("clip_finetune",),
        "checkpoint_note": "Requires CLIP/best.pt",
    },
)

MODEL_META_BY_KEY: Dict[str, Dict[str, Any]] = {m["key"]: m for m in MODEL_META}

EVAL_RESULT_SUBDIRS: Dict[str, str] = {
    "e5_large": "E5",
    "nfnet_f0": "NF-Net",
    "late_fusion": "Late-fusion",
    "early_concat": "early-fusion",
    "clip_frozen": "CLIP-frozen",
    "clip_finetune": "CLIP",
}

DEFAULT_EVAL_PARAMS: Dict[str, Dict[str, float]] = {
    "e5_large": {"tau": 0.50},
    "nfnet_f0": {"tau": 0.40},
    "late_fusion": {"tau": 0.40, "alpha": 0.40},
    "early_concat": {"tau": 0.35},
    "clip_frozen": {"tau": 0.75, "alpha": 0.30},
    "clip_finetune": {"tau": 0.50},
}

CHECKPOINT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "e5_large": (
        "E5.pt",
        "E5-Large.pt",
        "e5_large.pt",
        "E5-Large/run/best.pt",
        "E5-Large/best.pt",
        "E5/run/best.pt",
        "E5/best.pt",
        "e5_large/run/best.pt",
        "e5_large/best.pt",
        "e5_best.pt",
    ),
    "nfnet_f0": (
        "NFNet-f0.pt",
        "NFNet-F0.pt",
        "NFNet.pt",
        "nfnet_f0.pt",
        "NFNet-F0/run/best.pt",
        "NFNet-F0/best.pt",
        "NF-Net/run/best.pt",
        "NF-Net/best.pt",
        "nfnet_f0/run/best.pt",
        "nfnet_f0/best.pt",
        "nfnet_best.pt",
    ),
    "early_concat": (
        "Earlyfusion.pt",
        "EarlyFusion.pt",
        "EarlyConcat.pt",
        "early_concat.pt",
        "EarlyConcat/run/best.pt",
        "EarlyConcat/best.pt",
        "early-fusion/run/best.pt",
        "early-fusion/best.pt",
        "early_concat/run/best.pt",
        "early_concat/best.pt",
        "early_concat_best.pt",
    ),
    "clip_finetune": (
        "CLIP.pt",
        "clip_finetune.pt",
        "CLIP/run/best.pt",
        "CLIP/best.pt",
        "clip_finetune/run/best.pt",
        "clip_finetune/best.pt",
        "clip_best.pt",
    ),
}


@dataclass(frozen=True)
class ModelStatus:
    """Checkpoint readiness status for one model."""

    code: str
    key: str
    name: str
    modality: str
    ready: bool
    checkpoint_path: Optional[Path]
    detail: str


@dataclass(frozen=True)
class ModelPrediction:
    """Pairwise comparison output for one model."""

    code: str
    key: str
    name: str
    modality: str
    available: bool
    is_same: Optional[bool]
    cosine: Optional[float]
    threshold: float
    margin: Optional[float]
    latency_ms: Optional[float]
    note: str = ""


@dataclass(frozen=True)
class DemoSample:
    """Pre-loaded product pair from the test split for quick testing."""

    label: str
    description: str
    language: str
    expected_same: bool
    title_a: str
    image_a_bytes: bytes
    title_b: str
    image_b_bytes: bytes


def load_locked_eval_params(repo_root: Optional[Path] = None) -> Dict[str, Dict[str, float]]:
    """Load locked Base validation thresholds and fusion weights from evaluation/*/result.json."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    params: Dict[str, Dict[str, float]] = {k: dict(v) for k, v in DEFAULT_EVAL_PARAMS.items()}
    eval_dir = root / "evaluation"
    if not eval_dir.is_dir():
        return params

    for key, subdir in EVAL_RESULT_SUBDIRS.items():
        res_file = eval_dir / subdir / "result.json"
        if not res_file.is_file():
            continue
        try:
            data = read_json(res_file)
        except Exception:
            continue
        val = data.get("validation") if isinstance(data.get("validation"), dict) else {}
        tau = data.get("best_val_tau", val.get("val_best_tau"))
        if tau is not None:
            params[key]["tau"] = float(tau)
        alpha = data.get("best_alpha", val.get("alpha"))
        if alpha is not None:
            params[key]["alpha"] = float(alpha)
    return params


def default_checkpoints_dir(repo_root: Optional[Path] = None) -> Path:
    """Resolve default checkpoint directory: SHOPEE_RESULTS env var, trained_models/, or result/."""
    env_dir = os.environ.get("SHOPEE_RESULTS", "").strip()
    if env_dir:
        return Path(env_dir)
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    trained_dir = root / "trained_models"
    if trained_dir.is_dir():
        return trained_dir
    return root / "result"


def discover_checkpoints(results_root: Path) -> Dict[str, Optional[Path]]:
    """Search candidate directories under results_root for the 4 trainable best.pt files."""
    root = Path(results_root)
    found: Dict[str, Optional[Path]] = {key: None for key in CHECKPOINT_CANDIDATES}
    if not root.exists():
        return found

    bases = [root]
    exp_dir = root / "exp_seed2000"
    if exp_dir.is_dir():
        bases.append(exp_dir)

    for key, rel_candidates in CHECKPOINT_CANDIDATES.items():
        for base in bases:
            for rel in rel_candidates:
                candidate = base / rel
                if candidate.is_file():
                    found[key] = candidate
                    break
            if found[key] is not None:
                break
    return found


def load_demo_samples(repo_root: Optional[Path] = None) -> List[DemoSample]:
    """Deterministically load 4 demo product pairs from test_en and test_vi if available."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    data_dir = root / "data" / "processed"
    zip_path = data_dir / "images.zip"
    splits_dir = data_dir / "splits"
    if not zip_path.is_file() or not splits_dir.is_dir():
        return []

    configs = [
        ("test_en.csv", "EN", "EN — Same Product", "Matching English listing pair from test_en"),
        ("test_vi.csv", "VI", "VI — Same Product", "Matching Vietnamese listing pair from test_vi"),
    ]
    samples: List[DemoSample] = []

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = set(zf.namelist())

            for csv_name, lang, same_label, same_desc in configs:
                csv_path = splits_dir / csv_name
                if not csv_path.is_file():
                    continue
                with open(csv_path, encoding="utf-8-sig", newline="") as f:
                    rows = [r for r in csv.DictReader(f) if r.get("zip_member") in members]

                by_group: Dict[str, List[Dict[str, str]]] = {}
                for row in rows:
                    by_group.setdefault(row["label_group"], []).append(row)

                used_groups: set[str] = set()
                for gid, grp_rows in by_group.items():
                    if len(grp_rows) >= 2:
                        r_a, r_b = grp_rows[0], grp_rows[1]
                        used_groups.add(gid)
                        samples.append(
                            DemoSample(
                                label=same_label,
                                description=same_desc,
                                language=lang,
                                expected_same=True,
                                title_a=r_a["title"],
                                image_a_bytes=zf.read(r_a["zip_member"]),
                                title_b=r_b["title"],
                                image_b_bytes=zf.read(r_b["zip_member"]),
                            )
                        )
                        break

                diff_rows: List[Dict[str, str]] = []
                seen_diff_groups: set[str] = set()
                for row in rows:
                    gid = row["label_group"]
                    if gid in used_groups or gid in seen_diff_groups:
                        continue
                    seen_diff_groups.add(gid)
                    diff_rows.append(row)
                    if len(diff_rows) == 2:
                        break

                if len(diff_rows) == 2:
                    r_a, r_b = diff_rows
                    samples.append(
                        DemoSample(
                            label=f"{lang} — Different Products",
                            description=f"Non-matching {'English' if lang == 'EN' else 'Vietnamese'} pair from {csv_name[:-4]}",
                            language=lang,
                            expected_same=False,
                            title_a=r_a["title"],
                            image_a_bytes=zf.read(r_a["zip_member"]),
                            title_b=r_b["title"],
                            image_b_bytes=zf.read(r_b["zip_member"]),
                        )
                    )
    except (OSError, zipfile.BadZipFile, KeyError):
        return []

    same_samples = [s for s in samples if s.expected_same]
    diff_samples = [s for s in samples if not s.expected_same]
    return same_samples + diff_samples


def _expand_dependencies(keys: Sequence[str]) -> List[str]:
    """Ensure M1 and M2 are included whenever M3 or M4 is requested."""
    requested = set(keys)
    if "late_fusion" in requested or "early_concat" in requested:
        requested.add("e5_large")
        requested.add("nfnet_f0")
    return [k for k in MODEL_ORDER if k in requested]


def _extract_state_and_num_classes(ckpt_path: Path, default_classes: int = 2389) -> Tuple[Dict[str, torch.Tensor], int]:
    saved = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(saved, dict) and isinstance(saved.get("model"), dict):
        state = saved["model"]
    elif isinstance(saved, dict):
        state = saved
    else:
        raise RuntimeError(f"Unsupported checkpoint format at {ckpt_path}")

    arc_w = state.get("arc_head.weight")
    num_classes = int(arc_w.shape[0]) if arc_w is not None and hasattr(arc_w, "shape") else default_classes
    return state, num_classes


class PairwiseInferenceEngine:
    """Compare two uploaded product items using Base embeddings across up to 6 models."""

    def __init__(
        self,
        results_root: Path,
        pretrained_dir: Optional[Path] = None,
        repo_root: Optional[Path] = None,
        device: str = "auto",
    ):
        self.repo_root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
        self.results_root = Path(results_root)
        self.pretrained_dir = Path(pretrained_dir) if pretrained_dir is not None else (self.repo_root / "pretrained")
        self.paths = RuntimePaths(
            raw_dir=self.repo_root / "data" / "raw",
            data_dir=self.repo_root / "data" / "processed",
            results_dir=self.results_root,
            pretrained_dir=self.pretrained_dir,
            work_dir=self.repo_root / "data" / "processed",
            device=device,
        )
        self.device = resolve_device(self.paths)
        self.checkpoints = discover_checkpoints(self.results_root)
        self.eval_params = load_locked_eval_params(self.repo_root)
        self.bundles: Dict[str, Any] = {}

    def get_model_statuses(self) -> List[ModelStatus]:
        """Return readiness status for all 6 thesis models without loading weights."""
        statuses: List[ModelStatus] = []
        for meta in MODEL_META:
            key = meta["key"]
            reqs = meta["required_checkpoints"]
            missing = [req for req in reqs if self.checkpoints.get(req) is None]
            ready = len(missing) == 0
            own_ckpt = self.checkpoints.get(key) if key in self.checkpoints else None

            if key == "clip_frozen":
                detail = "Ready (pretrained OpenCLIP)"
            elif key == "late_fusion":
                detail = (
                    "Ready (reuses M1 + M2)"
                    if ready
                    else f"Missing dependency checkpoint: {', '.join(missing)}"
                )
            elif ready:
                detail = f"Ready ({own_ckpt.name})" if own_ckpt is not None else "Ready"
            else:
                detail = meta["checkpoint_note"]

            statuses.append(
                ModelStatus(
                    code=meta["code"],
                    key=key,
                    name=meta["name"],
                    modality=meta["modality"],
                    ready=ready,
                    checkpoint_path=own_ckpt,
                    detail=detail,
                )
            )
        return statuses

    def is_model_ready(self, key: str) -> bool:
        """Check whether required checkpoints exist for a given model key."""
        reqs = MODEL_META_BY_KEY[key]["required_checkpoints"]
        return all(self.checkpoints.get(req) is not None for req in reqs)

    def load_models(
        self,
        selected_keys: Optional[Sequence[str]] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Load requested ready models into memory once for fast repeated comparisons."""
        keys = _expand_dependencies(selected_keys if selected_keys is not None else MODEL_ORDER)
        for key in keys:
            if key == "late_fusion":
                continue
            if key in self.bundles or not self.is_model_ready(key):
                continue

            meta = MODEL_META_BY_KEY[key]
            if progress_cb is not None:
                progress_cb(f"Loading {meta['code']}: {meta['name']}...")

            spec = MODEL_SPECS[key]
            if key == "clip_frozen":
                bundle = build_model_bundle(spec, num_classes=0, paths=self.paths, pretrained=True)
            else:
                ckpt_path = self.checkpoints[key]
                assert ckpt_path is not None
                state, num_classes = _extract_state_and_num_classes(ckpt_path)
                bundle = build_model_bundle(spec, num_classes=num_classes, paths=self.paths, pretrained=True)
                load_trainable_state_dict(bundle.model, state, skip_prefixes=("arc_head.",))

            bundle.model.to(self.device)
            bundle.model.eval()
            self.bundles[key] = bundle

    def encode_early_concat_from_base(self, img_emb: np.ndarray, txt_emb: np.ndarray) -> np.ndarray:
        """Compute L2-normalized Early Concat MLP embeddings from precomputed NFNet + E5 vectors."""
        if "early_concat" not in self.bundles:
            self.load_models(selected_keys=("early_concat",))
        if "early_concat" not in self.bundles:
            raise RuntimeError("Model 'early_concat' is not available (checkpoint missing).")
        bundle = self.bundles["early_concat"]
        img_n = l2_normalize(np.asarray(img_emb, dtype=np.float32))
        txt_n = l2_normalize(np.asarray(txt_emb, dtype=np.float32))
        concat = np.concatenate([img_n, txt_n], axis=1).astype(np.float32)
        with torch.inference_mode():
            feat_t = torch.from_numpy(concat).to(self.device)
            emb = bundle.model.encode_batch({"features": feat_t}).float().cpu().numpy()
        return l2_normalize(emb)

    def encode_items(
        self,
        images: Sequence[Image.Image],
        titles: Sequence[str],
        model_key: str,
    ) -> Dict[str, np.ndarray]:
        """Encode one or more (image, title) items into L2-normalized Base embeddings for `model_key`.

        For `late_fusion` and `early_concat`, the returned dictionary also includes the intermediate
        `e5_large` and `nfnet_f0` matrices so callers (e.g. SQLite catalog) can cache them for free.
        """
        if model_key not in MODEL_SPECS:
            raise KeyError(f"Unknown model_key '{model_key}'. Valid keys: {list(MODEL_SPECS)}")
        if len(images) != len(titles):
            raise ValueError(f"images ({len(images)}) and titles ({len(titles)}) must have the same length.")
        if len(titles) == 0:
            return {}

        self.load_models(selected_keys=(model_key,))
        clean_titles = [str(t).strip() for t in titles]

        out: Dict[str, np.ndarray] = {}
        with torch.inference_mode():
            if model_key in ("e5_large", "late_fusion", "early_concat"):
                if "e5_large" not in self.bundles:
                    raise RuntimeError("Model 'e5_large' is not available (checkpoint missing).")
                bundle = self.bundles["e5_large"]
                spec = MODEL_SPECS["e5_large"]
                batch = bundle.collate_fn([{"text": spec.text_prefix + t} for t in clean_titles])
                batch = move_batch_to_device(batch, self.device)
                txt_out = bundle.model.encode_batch(batch).float().cpu().numpy()
                out["e5_large"] = l2_normalize(txt_out)

            if model_key in ("nfnet_f0", "late_fusion", "early_concat"):
                if "nfnet_f0" not in self.bundles:
                    raise RuntimeError("Model 'nfnet_f0' is not available (checkpoint missing).")
                bundle = self.bundles["nfnet_f0"]
                rgb_imgs = [im.convert("RGB") for im in images]
                img_tensor = torch.stack([bundle.eval_transform(im) for im in rgb_imgs], dim=0)
                batch = move_batch_to_device({"image": img_tensor}, self.device)
                img_out = bundle.model.encode_batch(batch).float().cpu().numpy()
                out["nfnet_f0"] = l2_normalize(img_out)

            if model_key == "late_fusion":
                alpha = float(self.eval_params["late_fusion"].get("alpha", 0.40))
                out["late_fusion"] = fuse_weighted_concat(out["nfnet_f0"], out["e5_large"], alpha=alpha)

            elif model_key == "early_concat":
                out["early_concat"] = self.encode_early_concat_from_base(out["nfnet_f0"], out["e5_large"])

            elif model_key == "clip_frozen":
                if "clip_frozen" not in self.bundles:
                    raise RuntimeError("Model 'clip_frozen' is not available.")
                bundle = self.bundles["clip_frozen"]
                alpha = float(self.eval_params["clip_frozen"].get("alpha", 0.30))
                rgb_imgs = [im.convert("RGB") for im in images]
                batch = bundle.collate_fn(
                    [{"image": bundle.eval_transform(im), "text": t} for im, t in zip(rgb_imgs, clean_titles)]
                )
                batch = move_batch_to_device(batch, self.device)
                c_img, c_txt = bundle.model.encode_towers(batch)
                out["clip_frozen"] = fuse_weighted_concat(
                    c_img.float().cpu().numpy(),
                    c_txt.float().cpu().numpy(),
                    alpha=alpha,
                )

            elif model_key == "clip_finetune":
                if "clip_finetune" not in self.bundles:
                    raise RuntimeError("Model 'clip_finetune' is not available (checkpoint missing).")
                bundle = self.bundles["clip_finetune"]
                rgb_imgs = [im.convert("RGB") for im in images]
                batch = bundle.collate_fn(
                    [{"image": bundle.eval_transform(im), "text": t} for im, t in zip(rgb_imgs, clean_titles)]
                )
                batch = move_batch_to_device(batch, self.device)
                emb = bundle.model.encode_batch(batch).float().cpu().numpy()
                out["clip_finetune"] = l2_normalize(emb)

        return out

    def encode_single(
        self,
        image: Image.Image,
        title: str,
        model_key: str,
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """Encode a single uploaded (image, title) product and return (1D vectors by model, latency_ms)."""
        if not isinstance(image, Image.Image):
            raise ValueError("image must be a PIL.Image instance.")
        t0 = time.perf_counter()
        mats = self.encode_items(images=[image], titles=[title], model_key=model_key)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        vecs = {k: v[0] for k, v in mats.items()}
        return vecs, latency_ms

    def compare_pair(
        self,
        image_a: Image.Image,
        title_a: str,
        image_b: Image.Image,
        title_b: str,
        thresholds_override: Optional[Dict[str, float]] = None,
        selected_keys: Optional[Sequence[str]] = None,
    ) -> List[ModelPrediction]:
        """Compute Base cosine similarity and binary match verdicts for two items across models."""
        if not isinstance(image_a, Image.Image) or not isinstance(image_b, Image.Image):
            raise ValueError("Both image_a and image_b must be PIL.Image instances.")

        rgb_a = image_a.convert("RGB")
        rgb_b = image_b.convert("RGB")
        clean_a = str(title_a).strip()
        clean_b = str(title_b).strip()

        active_set = set(selected_keys) if selected_keys is not None else set(MODEL_ORDER)
        need_m1 = "e5_large" in active_set or "late_fusion" in active_set or "early_concat" in active_set
        need_m2 = "nfnet_f0" in active_set or "late_fusion" in active_set or "early_concat" in active_set

        thresholds: Dict[str, float] = {}
        for key in MODEL_ORDER:
            if thresholds_override and key in thresholds_override:
                thresholds[key] = float(thresholds_override[key])
            else:
                thresholds[key] = float(self.eval_params[key]["tau"])

        txt_emb: Optional[np.ndarray] = None
        img_emb: Optional[np.ndarray] = None
        m1_latency = 0.0
        m2_latency = 0.0

        predictions: Dict[str, ModelPrediction] = {}

        with torch.inference_mode():
            if need_m1 and "e5_large" in self.bundles:
                bundle = self.bundles["e5_large"]
                spec = MODEL_SPECS["e5_large"]
                t0 = time.perf_counter()
                batch = bundle.collate_fn(
                    [
                        {"text": spec.text_prefix + clean_a},
                        {"text": spec.text_prefix + clean_b},
                    ]
                )
                batch = move_batch_to_device(batch, self.device)
                txt_out = bundle.model.encode_batch(batch).float().cpu().numpy()
                txt_emb = l2_normalize(txt_out)
                m1_latency = (time.perf_counter() - t0) * 1000.0

            if need_m2 and "nfnet_f0" in self.bundles:
                bundle = self.bundles["nfnet_f0"]
                t0 = time.perf_counter()
                img_tensor = torch.stack(
                    [bundle.eval_transform(rgb_a), bundle.eval_transform(rgb_b)],
                    dim=0,
                )
                batch = move_batch_to_device({"image": img_tensor}, self.device)
                img_out = bundle.model.encode_batch(batch).float().cpu().numpy()
                img_emb = l2_normalize(img_out)
                m2_latency = (time.perf_counter() - t0) * 1000.0

            for meta in MODEL_META:
                key = meta["key"]
                code = meta["code"]
                name = meta["name"]
                modality = meta["modality"]
                tau = thresholds[key]

                if key not in active_set:
                    predictions[key] = ModelPrediction(
                        code=code,
                        key=key,
                        name=name,
                        modality=modality,
                        available=False,
                        is_same=None,
                        cosine=None,
                        threshold=tau,
                        margin=None,
                        latency_ms=None,
                        note="Deselected in sidebar",
                    )
                    continue

                if key == "e5_large":
                    if txt_emb is None:
                        predictions[key] = self._unavailable_pred(meta, tau)
                    else:
                        cos = float(np.dot(txt_emb[0], txt_emb[1]))
                        predictions[key] = self._make_pred(meta, cos, tau, m1_latency, "Text encoder")

                elif key == "nfnet_f0":
                    if img_emb is None:
                        predictions[key] = self._unavailable_pred(meta, tau)
                    else:
                        cos = float(np.dot(img_emb[0], img_emb[1]))
                        predictions[key] = self._make_pred(meta, cos, tau, m2_latency, "Image encoder")

                elif key == "late_fusion":
                    if img_emb is None or txt_emb is None:
                        predictions[key] = self._unavailable_pred(meta, tau)
                    else:
                        alpha = float(self.eval_params["late_fusion"].get("alpha", 0.40))
                        t0 = time.perf_counter()
                        fused = fuse_weighted_concat(img_emb, txt_emb, alpha=alpha)
                        cos = float(np.dot(fused[0], fused[1]))
                        dt = (time.perf_counter() - t0) * 1000.0
                        predictions[key] = self._make_pred(
                            meta,
                            cos,
                            tau,
                            dt,
                            f"α={alpha:.2f}; reuses M1 + M2",
                        )

                elif key == "early_concat":
                    if img_emb is None or txt_emb is None or "early_concat" not in self.bundles:
                        predictions[key] = self._unavailable_pred(meta, tau)
                    else:
                        bundle = self.bundles["early_concat"]
                        t0 = time.perf_counter()
                        # Must preserve [img_emb ; txt_emb] order matching EmbeddingPairDataset.
                        concat = np.concatenate([img_emb, txt_emb], axis=1).astype(np.float32)
                        feat_t = torch.from_numpy(concat).to(self.device)
                        emb = l2_normalize(bundle.model.encode_batch({"features": feat_t}).float().cpu().numpy())
                        cos = float(np.dot(emb[0], emb[1]))
                        dt = (time.perf_counter() - t0) * 1000.0
                        predictions[key] = self._make_pred(
                            meta,
                            cos,
                            tau,
                            dt,
                            "MLP head over M2 + M1",
                        )

                elif key == "clip_frozen":
                    if "clip_frozen" not in self.bundles:
                        predictions[key] = self._unavailable_pred(meta, tau)
                    else:
                        bundle = self.bundles["clip_frozen"]
                        alpha = float(self.eval_params["clip_frozen"].get("alpha", 0.30))
                        t0 = time.perf_counter()
                        batch = bundle.collate_fn(
                            [
                                {"image": bundle.eval_transform(rgb_a), "text": clean_a},
                                {"image": bundle.eval_transform(rgb_b), "text": clean_b},
                            ]
                        )
                        batch = move_batch_to_device(batch, self.device)
                        c_img, c_txt = bundle.model.encode_towers(batch)
                        fused = fuse_weighted_concat(
                            c_img.float().cpu().numpy(),
                            c_txt.float().cpu().numpy(),
                            alpha=alpha,
                        )
                        cos = float(np.dot(fused[0], fused[1]))
                        dt = (time.perf_counter() - t0) * 1000.0
                        predictions[key] = self._make_pred(
                            meta,
                            cos,
                            tau,
                            dt,
                            f"α={alpha:.2f}; pretrained OpenCLIP",
                        )

                elif key == "clip_finetune":
                    if "clip_finetune" not in self.bundles:
                        predictions[key] = self._unavailable_pred(meta, tau)
                    else:
                        bundle = self.bundles["clip_finetune"]
                        t0 = time.perf_counter()
                        batch = bundle.collate_fn(
                            [
                                {"image": bundle.eval_transform(rgb_a), "text": clean_a},
                                {"image": bundle.eval_transform(rgb_b), "text": clean_b},
                            ]
                        )
                        batch = move_batch_to_device(batch, self.device)
                        emb = l2_normalize(bundle.model.encode_batch(batch).float().cpu().numpy())
                        cos = float(np.dot(emb[0], emb[1]))
                        dt = (time.perf_counter() - t0) * 1000.0
                        predictions[key] = self._make_pred(
                            meta,
                            cos,
                            tau,
                            dt,
                            "Fine-tuned OpenCLIP + ArcFace MLP",
                        )

        return [predictions[key] for key in MODEL_ORDER]

    def _encode_e5_texts(self, titles: Sequence[str]) -> np.ndarray:
        bundle = self.bundles["e5_large"]
        spec = MODEL_SPECS["e5_large"]
        with torch.inference_mode():
            batch = bundle.collate_fn([{"text": spec.text_prefix + str(t).strip()} for t in titles])
            batch = move_batch_to_device(batch, self.device)
            txt_out = bundle.model.encode_batch(batch).float().cpu().numpy()
        return l2_normalize(txt_out)

    def _encode_nfnet_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        bundle = self.bundles["nfnet_f0"]
        with torch.inference_mode():
            img_tensor = torch.stack([bundle.eval_transform(im.convert("RGB")) for im in images], dim=0)
            batch = move_batch_to_device({"image": img_tensor}, self.device)
            img_out = bundle.model.encode_batch(batch).float().cpu().numpy()
        return l2_normalize(img_out)

    def _encode_clip_texts(self, model_key: str, titles: Sequence[str]) -> np.ndarray:
        bundle = self.bundles[model_key]
        spec = MODEL_SPECS[model_key]
        clean = [str(t).strip() for t in titles]
        try:
            tokens = bundle.tokenizer(clean, context_length=spec.max_len)
        except TypeError:
            tokens = bundle.tokenizer(clean)
        with torch.inference_mode():
            tokens = tokens.to(self.device)
            txt = F.normalize(bundle.model.clip.encode_text(tokens).float(), p=2, dim=1)
        return txt.cpu().numpy().astype(np.float32)

    def _encode_clip_images(self, model_key: str, images: Sequence[Image.Image]) -> np.ndarray:
        bundle = self.bundles[model_key]
        with torch.inference_mode():
            img_tensor = torch.stack([bundle.eval_transform(im.convert("RGB")) for im in images], dim=0).to(self.device)
            img = F.normalize(bundle.model.clip.encode_image(img_tensor).float(), p=2, dim=1)
        return img.cpu().numpy().astype(np.float32)

    def _encode_clip_finetune_from_towers(self, img_emb: np.ndarray, txt_emb: np.ndarray) -> np.ndarray:
        bundle = self.bundles["clip_finetune"]
        img_n = l2_normalize(np.asarray(img_emb, dtype=np.float32))
        txt_n = l2_normalize(np.asarray(txt_emb, dtype=np.float32))
        concat = np.concatenate([img_n, txt_n], axis=1).astype(np.float32)
        with torch.inference_mode():
            feat_t = torch.from_numpy(concat).to(self.device)
            emb = bundle.model.fusion_mlp(feat_t).float().cpu().numpy()
        return l2_normalize(emb)

    def explain_pair(
        self,
        model_key: str,
        image_a: Optional[Image.Image],
        title_a: str,
        image_b: Optional[Image.Image],
        title_b: str,
        alpha: float = 0.52,
        output_size: int = 280,
        max_words: int = 32,
    ) -> PairExplanationResult:
        """Compute modality-aware explanation (Grad-CAM and/or Word Occlusion) for one thesis model.

        - Text-only (M1): Text Occlusion only
        - Image-only (M2): Grad-CAM only
        - Multimodal (M3, M4, M5, M6): both Grad-CAM and Text Occlusion
        """
        if model_key not in MODEL_META_BY_KEY:
            raise KeyError(f"Unknown model_key '{model_key}'. Valid keys: {list(MODEL_META_BY_KEY)}")
        if not self.is_model_ready(model_key):
            raise RuntimeError(f"Model '{model_key}' is not ready (checkpoint missing).")

        t0 = time.perf_counter()
        self.load_models(selected_keys=(model_key,))
        modality = str(MODEL_META_BY_KEY[model_key]["modality"])
        clean_a = str(title_a).strip()
        clean_b = str(title_b).strip()

        gradcam_res: Optional[PairGradCAMResult] = None
        text_res = None

        if model_key == "e5_large":
            text_res = compute_pair_text_occlusion(
                title_a=clean_a,
                title_b=clean_b,
                encode_for_a_fn=self._encode_e5_texts,
                encode_for_b_fn=self._encode_e5_texts,
                model_key="e5_large",
                method_label="E5-Large Word Occlusion",
                max_words=max_words,
            )

        elif model_key == "nfnet_f0":
            if image_a is None or image_b is None:
                raise ValueError("Both image_a and image_b are required for NFNet-F0 Grad-CAM.")
            bundle = self.bundles["nfnet_f0"]
            gradcam_res = compute_nfnet_pair_gradcam(
                model=bundle.model,
                eval_transform=bundle.eval_transform,
                image_a=image_a,
                image_b=image_b,
                device=self.device,
                model_key="nfnet_f0",
                method_label="NFNet-F0 Grad-CAM",
                alpha=alpha,
                output_size=output_size,
            )

        elif model_key == "late_fusion":
            if image_a is None or image_b is None:
                raise ValueError("Both image_a and image_b are required for Late Fusion explanation.")
            alpha_lf = float(self.eval_params["late_fusion"].get("alpha", 0.40))
            nf_bundle = self.bundles["nfnet_f0"]
            gradcam_res = compute_nfnet_pair_gradcam(
                model=nf_bundle.model,
                eval_transform=nf_bundle.eval_transform,
                image_a=image_a,
                image_b=image_b,
                device=self.device,
                model_key="late_fusion",
                method_label=f"NFNet-F0 Grad-CAM (Late Fusion image branch, α={alpha_lf:.2f})",
                alpha=alpha,
                output_size=output_size,
            )
            img_embs = self._encode_nfnet_images([image_a, image_b])
            img_a_fixed = img_embs[0:1]
            img_b_fixed = img_embs[1:2]
            text_res = compute_pair_text_occlusion(
                title_a=clean_a,
                title_b=clean_b,
                encode_for_a_fn=lambda texts: fuse_weighted_concat(
                    np.repeat(img_a_fixed, len(texts), axis=0),
                    self._encode_e5_texts(texts),
                    alpha=alpha_lf,
                ),
                encode_for_b_fn=lambda texts: fuse_weighted_concat(
                    np.repeat(img_b_fixed, len(texts), axis=0),
                    self._encode_e5_texts(texts),
                    alpha=alpha_lf,
                ),
                model_key="late_fusion",
                method_label=f"E5-Large Word Occlusion (Late Fusion text branch, 1-α={1.0 - alpha_lf:.2f})",
                max_words=max_words,
            )

        elif model_key == "early_concat":
            if image_a is None or image_b is None:
                raise ValueError("Both image_a and image_b are required for Early Concat explanation.")
            nf_bundle = self.bundles["nfnet_f0"]
            ec_bundle = self.bundles["early_concat"]
            txt_orig = self._encode_e5_texts([clean_a, clean_b])
            img_orig = self._encode_nfnet_images([image_a, image_b])
            gradcam_res = compute_nfnet_pair_gradcam(
                model=nf_bundle.model,
                eval_transform=nf_bundle.eval_transform,
                image_a=image_a,
                image_b=image_b,
                device=self.device,
                model_key="early_concat",
                method_label="NFNet-F0 + Early Concat MLP Grad-CAM",
                early_concat_model=ec_bundle.model,
                txt_emb_a=txt_orig[0],
                txt_emb_b=txt_orig[1],
                alpha=alpha,
                output_size=output_size,
            )
            img_a_fixed = img_orig[0:1]
            img_b_fixed = img_orig[1:2]
            text_res = compute_pair_text_occlusion(
                title_a=clean_a,
                title_b=clean_b,
                encode_for_a_fn=lambda texts: self.encode_early_concat_from_base(
                    np.repeat(img_a_fixed, len(texts), axis=0),
                    self._encode_e5_texts(texts),
                ),
                encode_for_b_fn=lambda texts: self.encode_early_concat_from_base(
                    np.repeat(img_b_fixed, len(texts), axis=0),
                    self._encode_e5_texts(texts),
                ),
                model_key="early_concat",
                method_label="E5-Large + Early Concat MLP Word Occlusion",
                max_words=max_words,
            )

        elif model_key == "clip_frozen":
            if image_a is None or image_b is None:
                raise ValueError("Both image_a and image_b are required for OpenCLIP Frozen explanation.")
            alpha_cf = float(self.eval_params["clip_frozen"].get("alpha", 0.30))
            cf_bundle = self.bundles["clip_frozen"]
            gradcam_res = compute_clip_pair_gradcam(
                model=cf_bundle.model,
                eval_transform=cf_bundle.eval_transform,
                image_a=image_a,
                image_b=image_b,
                device=self.device,
                model_key="clip_frozen",
                method_label=f"OpenCLIP ViT-B/32 Grad-CAM (Frozen, α={alpha_cf:.2f})",
                alpha=alpha,
                output_size=output_size,
            )
            img_orig = self._encode_clip_images("clip_frozen", [image_a, image_b])
            img_a_fixed = img_orig[0:1]
            img_b_fixed = img_orig[1:2]
            text_res = compute_pair_text_occlusion(
                title_a=clean_a,
                title_b=clean_b,
                encode_for_a_fn=lambda texts: fuse_weighted_concat(
                    np.repeat(img_a_fixed, len(texts), axis=0),
                    self._encode_clip_texts("clip_frozen", texts),
                    alpha=alpha_cf,
                ),
                encode_for_b_fn=lambda texts: fuse_weighted_concat(
                    np.repeat(img_b_fixed, len(texts), axis=0),
                    self._encode_clip_texts("clip_frozen", texts),
                    alpha=alpha_cf,
                ),
                model_key="clip_frozen",
                method_label=f"OpenCLIP XLM-R Word Occlusion (Frozen, 1-α={1.0 - alpha_cf:.2f})",
                max_words=max_words,
            )

        elif model_key == "clip_finetune":
            if image_a is None or image_b is None:
                raise ValueError("Both image_a and image_b are required for OpenCLIP Fine-tuned explanation.")
            cft_bundle = self.bundles["clip_finetune"]
            img_orig = self._encode_clip_images("clip_finetune", [image_a, image_b])
            txt_orig = self._encode_clip_texts("clip_finetune", [clean_a, clean_b])
            gradcam_res = compute_clip_pair_gradcam(
                model=cft_bundle.model,
                eval_transform=cft_bundle.eval_transform,
                image_a=image_a,
                image_b=image_b,
                device=self.device,
                model_key="clip_finetune",
                method_label="OpenCLIP ViT-B/32 + Fusion MLP Grad-CAM",
                txt_emb_a=txt_orig[0],
                txt_emb_b=txt_orig[1],
                alpha=alpha,
                output_size=output_size,
            )
            img_a_fixed = img_orig[0:1]
            img_b_fixed = img_orig[1:2]
            text_res = compute_pair_text_occlusion(
                title_a=clean_a,
                title_b=clean_b,
                encode_for_a_fn=lambda texts: self._encode_clip_finetune_from_towers(
                    np.repeat(img_a_fixed, len(texts), axis=0),
                    self._encode_clip_texts("clip_finetune", texts),
                ),
                encode_for_b_fn=lambda texts: self._encode_clip_finetune_from_towers(
                    np.repeat(img_b_fixed, len(texts), axis=0),
                    self._encode_clip_texts("clip_finetune", texts),
                ),
                model_key="clip_finetune",
                method_label="OpenCLIP XLM-R + Fusion MLP Word Occlusion",
                max_words=max_words,
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return PairExplanationResult(
            model_key=model_key,
            modality=modality,
            gradcam=gradcam_res,
            text_occlusion=text_res,
            total_latency_ms=total_ms,
        )

    def explain_single(
        self,
        model_key: str,
        image: Optional[Image.Image],
        title: str,
        alpha: float = 0.52,
        output_size: int = 280,
        max_words: int = 32,
    ) -> SingleExplanationResult:
        """Compute modality-aware explanation for a single item (used when SQLite catalog is empty)."""
        if model_key not in MODEL_META_BY_KEY:
            raise KeyError(f"Unknown model_key '{model_key}'. Valid keys: {list(MODEL_META_BY_KEY)}")
        if not self.is_model_ready(model_key):
            raise RuntimeError(f"Model '{model_key}' is not ready (checkpoint missing).")

        t0 = time.perf_counter()
        self.load_models(selected_keys=(model_key,))
        modality = str(MODEL_META_BY_KEY[model_key]["modality"])
        clean_title = str(title).strip()

        gradcam_res: Optional[SingleGradCAMResult] = None
        text_res = None

        if model_key in ("nfnet_f0", "late_fusion", "early_concat") and image is not None:
            nf_bundle = self.bundles["nfnet_f0"]
            gradcam_res = compute_nfnet_single_gradcam(
                model=nf_bundle.model,
                eval_transform=nf_bundle.eval_transform,
                image=image,
                device=self.device,
                model_key=model_key,
                method_label="NFNet-F0 Grad-CAM",
                alpha=alpha,
                output_size=output_size,
            )
        elif model_key in ("clip_frozen", "clip_finetune") and image is not None:
            cb = self.bundles[model_key]
            gradcam_res = compute_clip_single_gradcam(
                model=cb.model,
                eval_transform=cb.eval_transform,
                image=image,
                device=self.device,
                model_key=model_key,
                method_label="OpenCLIP ViT-B/32 Grad-CAM",
                alpha=alpha,
                output_size=output_size,
            )

        if model_key in ("e5_large", "late_fusion", "early_concat") and clean_title:
            text_res = compute_single_text_occlusion(
                title=clean_title,
                encode_fn=self._encode_e5_texts,
                model_key=model_key,
                method_label="E5-Large Word Occlusion",
                max_words=max_words,
            )
        elif model_key in ("clip_frozen", "clip_finetune") and clean_title:
            text_res = compute_single_text_occlusion(
                title=clean_title,
                encode_fn=lambda texts: self._encode_clip_texts(model_key, texts),
                model_key=model_key,
                method_label="OpenCLIP XLM-R Word Occlusion",
                max_words=max_words,
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return SingleExplanationResult(
            model_key=model_key,
            modality=modality,
            gradcam=gradcam_res,
            text_occlusion=text_res,
            total_latency_ms=total_ms,
        )

    def explain_image_pair(
        self,
        image_a: Image.Image,
        image_b: Image.Image,
        alpha: float = 0.52,
        output_size: int = 280,
    ) -> PairGradCAMResult:
        """Compute NFNet-F0 pairwise Grad-CAM overlays for two images."""
        res = self.explain_pair(
            model_key="nfnet_f0",
            image_a=image_a,
            title_a="",
            image_b=image_b,
            title_b="",
            alpha=alpha,
            output_size=output_size,
        )
        assert res.gradcam is not None
        return res.gradcam

    def explain_single_image(
        self,
        image: Image.Image,
        target_vector: Optional[np.ndarray] = None,
        alpha: float = 0.52,
        output_size: int = 280,
    ) -> SingleGradCAMResult:
        """Compute NFNet-F0 Grad-CAM overlay for a single image."""
        if not self.is_model_ready("nfnet_f0"):
            raise RuntimeError("Model 'nfnet_f0' checkpoint is missing; Grad-CAM requires NFNet-F0.")
        if "nfnet_f0" not in self.bundles:
            self.load_models(selected_keys=("nfnet_f0",))
        bundle = self.bundles["nfnet_f0"]
        return compute_nfnet_single_gradcam(
            model=bundle.model,
            eval_transform=bundle.eval_transform,
            image=image,
            device=self.device,
            target_vector=target_vector,
            alpha=alpha,
            output_size=output_size,
        )

    def _unavailable_pred(self, meta: Dict[str, Any], tau: float) -> ModelPrediction:
        return ModelPrediction(
            code=meta["code"],
            key=meta["key"],
            name=meta["name"],
            modality=meta["modality"],
            available=False,
            is_same=None,
            cosine=None,
            threshold=tau,
            margin=None,
            latency_ms=None,
            note=meta["checkpoint_note"],
        )

    @staticmethod
    def _make_pred(
        meta: Dict[str, Any],
        cosine: float,
        tau: float,
        latency_ms: float,
        note: str,
    ) -> ModelPrediction:
        return ModelPrediction(
            code=meta["code"],
            key=meta["key"],
            name=meta["name"],
            modality=meta["modality"],
            available=True,
            is_same=bool(cosine >= tau),
            cosine=float(cosine),
            threshold=float(tau),
            margin=float(cosine - tau),
            latency_ms=float(latency_ms),
            note=note,
        )
