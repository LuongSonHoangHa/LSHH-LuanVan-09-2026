"""M5 & M6: Multilingual OpenCLIP (xlm-roberta-base-ViT-B-32) Frozen & Fine-tuned + ArcFace."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from shopee_match.config import ModelSpec
from shopee_match.data.transforms import CLIP_MEAN, CLIP_STD
from shopee_match.models.arcface import ArcMarginProduct
from shopee_match.models.layers import EarlyConcatFusionMLP


def _save_plain_clip_state(
    clip_model: nn.Module,
    flat_pt: Path,
    work_dir: Optional[Path] = None,
) -> None:
    """Persist OpenCLIP weights as a plain non-symlink .pt file safe on Drive FUSE."""
    flat_pt.parent.mkdir(parents=True, exist_ok=True)
    drive_tmp = flat_pt.with_suffix(".pt.tmp")
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        local_tmp = work_dir / f"{flat_pt.stem}.tmp.pt"
        try:
            torch.save(clip_model.state_dict(), local_tmp)
            shutil.copyfile(local_tmp, drive_tmp)
            os.replace(drive_tmp, flat_pt)
        finally:
            if local_tmp.exists():
                local_tmp.unlink()
            if drive_tmp.exists():
                drive_tmp.unlink()
    else:
        torch.save(clip_model.state_dict(), drive_tmp)
        os.replace(drive_tmp, flat_pt)


def _load_open_clip(
    spec: ModelSpec,
    cache_dir: Optional[Path] = None,
    work_dir: Optional[Path] = None,
):
    safe_name = f"{spec.backbone}__{spec.pretrained}".replace("/", "_").replace(":", "_")
    flat_pt = (cache_dir / f"{safe_name}.pt") if cache_dir is not None else None

    if flat_pt is not None and flat_pt.is_file() and flat_pt.stat().st_size > 100_000_000:
        try:
            clip_model, _, _ = open_clip.create_model_and_transforms(
                spec.backbone,
                pretrained=None,
            )
            state = torch.load(flat_pt, map_location="cpu", weights_only=True)
            clip_model.load_state_dict(state)
        except (OSError, RuntimeError, ValueError, EOFError):
            flat_pt.unlink(missing_ok=True)
        else:
            tokenizer = open_clip.get_tokenizer(spec.backbone)
            return clip_model, tokenizer

    local_cache = (work_dir / "open_clip_cache") if work_dir is not None else None
    kwargs: Dict[str, Any] = {}
    if local_cache is not None:
        local_cache.mkdir(parents=True, exist_ok=True)
        kwargs["cache_dir"] = str(local_cache)

    try:
        clip_model, _, _ = open_clip.create_model_and_transforms(
            spec.backbone,
            pretrained=spec.pretrained,
            **kwargs,
        )
        tokenizer = open_clip.get_tokenizer(spec.backbone)
    except (OSError, RuntimeError, ValueError, EOFError):
        if local_cache is None:
            raise
        shutil.rmtree(local_cache, ignore_errors=True)
        local_cache.mkdir(parents=True, exist_ok=True)
        clip_model, _, _ = open_clip.create_model_and_transforms(
            spec.backbone,
            pretrained=spec.pretrained,
            **kwargs,
        )
        tokenizer = open_clip.get_tokenizer(spec.backbone)

    if flat_pt is not None:
        _save_plain_clip_state(clip_model, flat_pt, work_dir=work_dir)
    return clip_model, tokenizer


def _unfreeze(obj: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, nn.Parameter):
        obj.requires_grad = True
    elif isinstance(obj, nn.Module):
        for p in obj.parameters():
            p.requires_grad = True


def _unfreeze_clip_towers(clip_model: nn.Module, unfreeze_vision: int, unfreeze_text: int) -> None:
    """Freeze all CLIP weights, then unfreeze the final blocks of both vision and text towers."""
    for p in clip_model.parameters():
        p.requires_grad = False

    # Vision ViT-B/32 tower
    v_resblocks = clip_model.visual.transformer.resblocks
    for block in v_resblocks[-unfreeze_vision:]:
        _unfreeze(block)
    _unfreeze(getattr(clip_model.visual, "ln_post", None))
    _unfreeze(getattr(clip_model.visual, "proj", None))

    # Text tower: HFTextEncoder (xlm-roberta-base) in CustomTextCLIP
    if hasattr(clip_model, "text"):
        text_mod = clip_model.text
        if hasattr(text_mod, "transformer") and hasattr(text_mod.transformer, "encoder"):
            layers = text_mod.transformer.encoder.layer
            for layer in layers[-unfreeze_text:]:
                _unfreeze(layer)
        elif hasattr(text_mod, "transformer") and hasattr(text_mod.transformer, "resblocks"):
            for block in text_mod.transformer.resblocks[-unfreeze_text:]:
                _unfreeze(block)
        else:
            raise RuntimeError("Unsupported OpenCLIP text tower layout for partial unfreezing.")
        _unfreeze(getattr(text_mod, "proj", None))
    elif hasattr(clip_model, "transformer") and hasattr(clip_model.transformer, "resblocks"):
        for block in clip_model.transformer.resblocks[-unfreeze_text:]:
            _unfreeze(block)
        _unfreeze(getattr(clip_model, "ln_final", None))
        _unfreeze(getattr(clip_model, "text_projection", None))
    else:
        raise RuntimeError("Could not locate text encoder blocks in OpenCLIP model.")

    n_vis = sum(p.numel() for p in clip_model.visual.parameters() if p.requires_grad)
    if hasattr(clip_model, "text"):
        n_txt = sum(p.numel() for p in clip_model.text.parameters() if p.requires_grad)
    else:
        n_txt = sum(
            p.numel()
            for n, p in clip_model.named_parameters()
            if not n.startswith("visual.") and p.requires_grad
        )
    assert n_vis > 0 and n_txt > 0, f"Unfreezing failed (vis={n_vis}, txt={n_txt})"


class OpenCLIPWrapper(nn.Module):
    """Unified wrapper for M5 (Frozen tower extraction) and M6 (Fine-tuned + Fusion MLP + ArcFace)."""

    def __init__(
        self,
        spec: ModelSpec,
        num_classes: int = 0,
        cache_dir: Optional[Path] = None,
        work_dir: Optional[Path] = None,
    ):
        super().__init__()
        self.spec = spec
        self.clip, self.tokenizer = _load_open_clip(
            spec,
            cache_dir=cache_dir,
            work_dir=work_dir,
        )

        mean = getattr(self.clip.visual, "image_mean", None) or CLIP_MEAN
        std = getattr(self.clip.visual, "image_std", None) or CLIP_STD
        self.image_mean = tuple(float(v) for v in mean)
        self.image_std = tuple(float(v) for v in std)

        if spec.trainable:
            _unfreeze_clip_towers(
                self.clip,
                unfreeze_vision=spec.unfreeze_vision_blocks,
                unfreeze_text=spec.unfreeze_text_layers,
            )
            self.fusion_mlp = EarlyConcatFusionMLP(
                in_dim=spec.tower_dim * 2,
                hidden_dim=spec.hidden_dim,
                embed_dim=spec.embed_dim,
                dropout=spec.dropout,
            )
            self.arc_head = ArcMarginProduct(spec.embed_dim, num_classes, s=spec.arc_s, m=spec.arc_m)
        else:
            for p in self.clip.parameters():
                p.requires_grad = False
            self.fusion_mlp = None
            self.arc_head = None

    def encode_towers(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return L2-normalized (image_emb, text_emb) each of shape [B, tower_dim]."""
        img = F.normalize(self.clip.encode_image(batch["image"]).float(), p=2, dim=1)
        txt = F.normalize(self.clip.encode_text(batch["text_tokens"]).float(), p=2, dim=1)
        return img, txt

    def encode_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        img, txt = self.encode_towers(batch)
        concat = torch.cat([img, txt], dim=1)
        if self.fusion_mlp is not None:
            return self.fusion_mlp(concat)
        return F.normalize(concat, p=2, dim=1)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        emb = self.encode_batch(batch)
        if labels is not None and self.arc_head is not None:
            return self.arc_head(emb, labels), emb
        return (emb,)

    def optimizer_param_groups(self, lr_backbone: float, lr_head: float) -> List[Dict[str, Any]]:
        if not self.spec.trainable:
            return []
        backbone_params = [p for p in self.clip.parameters() if p.requires_grad]
        head_params = list(self.fusion_mlp.parameters()) + list(self.arc_head.parameters())
        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]
