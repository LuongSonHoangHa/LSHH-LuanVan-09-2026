"""Model, transform, and dataset construction factory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch

from shopee_match.config import ModelSpec, RuntimePaths
from shopee_match.data.datasets import (
    ClipCollator,
    EmbeddingPairDataset,
    ImageDataset,
    MultiModalDataset,
    TextCollator,
    TextDataset,
)
from shopee_match.data.transforms import (
    CLIP_MEAN,
    CLIP_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_image_transforms,
)


@dataclass
class ModelBundle:
    """Bundled model instance plus its matched tokenizer, transforms, and collator."""

    model: Any
    tokenizer: Any = None
    train_transform: Any = None
    eval_transform: Any = None
    collate_fn: Optional[Callable] = None


def resolve_device(paths: RuntimePaths) -> torch.device:
    """Resolve torch.device from runtime configuration with strict CUDA check when requested."""
    req = paths.device.lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested (SHOPEE_DEVICE=cuda) but torch.cuda.is_available() is False. "
            "Switch Colab Runtime -> Change runtime type -> T4 GPU."
        )
    return torch.device(req)


def build_model_bundle(
    spec: ModelSpec,
    num_classes: int,
    paths: RuntimePaths,
    pretrained: bool = True,
) -> ModelBundle:
    """Instantiate model, tokenizer, image transforms, and collator for a ModelSpec."""
    hf_flat = paths.pretrained_dir / "flat_hf"
    clip_flat = paths.pretrained_dir / "flat_clip"

    if spec.key == "e5_large":
        from shopee_match.models.e5_text import E5ArcFaceModel, load_e5_tokenizer

        tokenizer = load_e5_tokenizer(spec, cache_dir=hf_flat, work_dir=paths.work_dir)
        model = E5ArcFaceModel(spec, num_classes=num_classes, cache_dir=hf_flat, work_dir=paths.work_dir)
        return ModelBundle(
            model=model,
            tokenizer=tokenizer,
            collate_fn=TextCollator(tokenizer, max_len=spec.max_len),
        )

    if spec.key == "nfnet_f0":
        from shopee_match.models.nfnet_image import NFNetArcFaceModel

        model = NFNetArcFaceModel(spec, num_classes=num_classes, pretrained=pretrained)
        mean = getattr(model, "image_mean", IMAGENET_MEAN)
        std = getattr(model, "image_std", IMAGENET_STD)
        return ModelBundle(
            model=model,
            train_transform=build_image_transforms(mean, std, is_train=True),
            eval_transform=build_image_transforms(mean, std, is_train=False),
        )

    if spec.key == "early_concat":
        from shopee_match.models.early_concat import EarlyConcatArcFaceModel

        model = EarlyConcatArcFaceModel(spec, num_classes=num_classes, in_dim=1024)
        return ModelBundle(model=model)

    if spec.key in ("clip_frozen", "clip_finetune"):
        from shopee_match.models.clip_model import OpenCLIPWrapper

        model = OpenCLIPWrapper(
            spec,
            num_classes=num_classes,
            cache_dir=clip_flat,
            work_dir=paths.work_dir,
        )
        mean = getattr(model, "image_mean", CLIP_MEAN)
        std = getattr(model, "image_std", CLIP_STD)
        return ModelBundle(
            model=model,
            tokenizer=model.tokenizer,
            train_transform=build_image_transforms(mean, std, is_train=True),
            eval_transform=build_image_transforms(mean, std, is_train=False),
            collate_fn=ClipCollator(model.tokenizer, context_length=spec.max_len),
        )

    raise ValueError(f"Model '{spec.key}' does not instantiate a neural model bundle.")


def build_dataset(
    spec: ModelSpec,
    rows: Sequence[Dict[str, str]],
    bundle: ModelBundle,
    is_train: bool,
    paths: RuntimePaths,
    label_map: Optional[Dict[str, int]] = None,
    img_emb: Optional[np.ndarray] = None,
    txt_emb: Optional[np.ndarray] = None,
):
    """Build the appropriate PyTorch Dataset for a model and split."""
    if spec.key == "e5_large":
        return TextDataset(
            rows=rows,
            label_map=label_map if is_train else None,
            prefix=spec.text_prefix,
        )
    if spec.key == "nfnet_f0":
        tf = bundle.train_transform if is_train else bundle.eval_transform
        return ImageDataset(
            rows=rows,
            archive_path=paths.images_zip,
            transform=tf,
            label_map=label_map if is_train else None,
        )
    if spec.key in ("clip_frozen", "clip_finetune"):
        tf = bundle.train_transform if is_train else bundle.eval_transform
        return MultiModalDataset(
            rows=rows,
            archive_path=paths.images_zip,
            transform=tf,
            label_map=label_map if is_train else None,
        )
    if spec.key == "early_concat":
        if img_emb is None or txt_emb is None:
            raise ValueError("EarlyConcat requires img_emb and txt_emb arrays.")
        return EmbeddingPairDataset(
            img_emb=img_emb,
            txt_emb=txt_emb,
            rows=rows,
            label_map=label_map if is_train else None,
        )
    raise ValueError(f"Unsupported dataset build for model '{spec.key}'.")

