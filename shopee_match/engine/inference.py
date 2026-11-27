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
from PIL import Image

from shopee_match.config import MODEL_ORDER, MODEL_SPECS, RuntimePaths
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
