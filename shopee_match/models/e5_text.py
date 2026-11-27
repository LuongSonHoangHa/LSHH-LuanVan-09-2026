"""M1: multilingual-E5-large + Partial Unfreezing + ArcFace."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from shopee_match.config import ModelSpec
from shopee_match.models.arcface import ArcMarginProduct
from shopee_match.models.layers import ProjectionHead, masked_mean_pool


def _valid_json_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 2:
        return False
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def _has_nonempty_weights(folder: Path) -> bool:
    for name in ("model.safetensors", "pytorch_model.bin"):
        p = folder / name
        if p.is_file() and p.stat().st_size > 10_000_000:
            return True
    return False


def _sync_plain_files(src_dir: Path, dst_dir: Path) -> None:
    """Copy plain non-symlink files into dst_dir atomically enough for Drive FUSE."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            target = dst_dir / item.name
            tmp = dst_dir / f".{item.name}.tmp.{os.getpid()}"
            shutil.copyfile(item, tmp)
            os.replace(tmp, target)


def _load_hf_with_recovery(
    loader_fn: Any,
    repo_id: str,
    flat_dir: Optional[Path],
    work_dir: Optional[Path],
    is_valid_fn: Any,
) -> Any:
    """Load HF artifact from a symlink-free Drive dir, auto-recovering via local SSD on corrupt cache."""
    if flat_dir is not None and is_valid_fn(flat_dir):
        try:
            return loader_fn(str(flat_dir))
        except Exception as exc:
            print(f"[WARN] Corrupted flat cache at {flat_dir} ({exc}); re-downloading...", flush=True)

    local_cache = (work_dir / "hf_cache") if work_dir is not None else None
    if local_cache is not None:
        local_cache.mkdir(parents=True, exist_ok=True)
    kwargs = {"cache_dir": str(local_cache)} if local_cache is not None else {}

    try:
        obj = loader_fn(repo_id, **kwargs)
    except Exception as exc:
        print(f"[WARN] HF load failed ({exc}); retrying with force_download=True...", flush=True)
        obj = loader_fn(repo_id, force_download=True, **kwargs)

    if flat_dir is not None:
        stage_root = (work_dir / "hf_flat_stage") if work_dir is not None else flat_dir.parent
        stage_dir = stage_root / f"stage_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            obj.save_pretrained(str(stage_dir))
            _sync_plain_files(stage_dir, flat_dir)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
    return obj


class E5ArcFaceModel(nn.Module):
    """Text branch: multilingual-E5-large (freeze embeddings + first 18 layers) + Projection + ArcFace."""

    def __init__(
        self,
        spec: ModelSpec,
        num_classes: int,
        cache_dir: Optional[Path] = None,
        work_dir: Optional[Path] = None,
    ):
        super().__init__()
        flat_dir = (cache_dir / "e5_large") if cache_dir is not None else None
        self.backbone = _load_hf_with_recovery(
            AutoModel.from_pretrained,
            spec.backbone,
            flat_dir=flat_dir,
            work_dir=work_dir,
            is_valid_fn=lambda d: _valid_json_file(d / "config.json") and _has_nonempty_weights(d),
        )

        for p in self.backbone.embeddings.parameters():
            p.requires_grad = False
        for idx, layer in enumerate(self.backbone.encoder.layer):
            if idx < spec.freeze_layers:
                for p in layer.parameters():
                    p.requires_grad = False
        if getattr(self.backbone, "pooler", None) is not None:
            for p in self.backbone.pooler.parameters():
                p.requires_grad = False

        hidden = int(self.backbone.config.hidden_size)
        self.head = ProjectionHead(hidden, spec.embed_dim)
        self.arc_head = ArcMarginProduct(spec.embed_dim, num_classes, s=spec.arc_s, m=spec.arc_m)

    def encode_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        pooled = masked_mean_pool(out.last_hidden_state, batch["attention_mask"])
        return self.head(pooled)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        emb = self.encode_batch(batch)
        if labels is not None:
            return self.arc_head(emb, labels), emb
        return (emb,)

    def optimizer_param_groups(self, lr_backbone: float, lr_head: float) -> List[Dict[str, Any]]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = list(self.head.parameters()) + list(self.arc_head.parameters())
        groups: List[Dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": lr_backbone})
        if head_params:
            groups.append({"params": head_params, "lr": lr_head})
        return groups


def load_e5_tokenizer(
    spec: ModelSpec,
    cache_dir: Optional[Path] = None,
    work_dir: Optional[Path] = None,
) -> Any:
    """Load HuggingFace tokenizer matching multilingual-E5-large."""
    flat_dir = (cache_dir / "e5_large") if cache_dir is not None else None
    return _load_hf_with_recovery(
        AutoTokenizer.from_pretrained,
        spec.backbone,
        flat_dir=flat_dir,
        work_dir=work_dir,
        is_valid_fn=lambda d: _valid_json_file(d / "tokenizer_config.json") and _valid_json_file(d / "tokenizer.json"),
    )

