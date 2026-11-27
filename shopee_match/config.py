"""Central configuration, model registry, and environment-based paths."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

SEED: int = 2000
SAVE_SECONDS: int = 600
HEARTBEAT_SECONDS: int = 60

SPLIT_RATIOS: Tuple[float, float, float] = (0.70, 0.10, 0.20)
IMAGE_SHORT_SIDE: int = 256
IMAGE_TRAIN_SIZE: int = 224
IMAGE_JPEG_QUALITY: int = 95

THRESHOLDS: Tuple[float, ...] = tuple(round(0.30 + 0.05 * i, 2) for i in range(13))
TOP_K_MATCHES: int = 50
RANKING_KS: Tuple[int, ...] = (1, 5, 10, 50)

DBA_K: int = 5
QE_K: int = 5
POST_ALPHA: float = 3.0
LATE_FUSION_ALPHAS: Tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7)

MODEL_ORDER: Tuple[str, ...] = (
    "e5_large",
    "nfnet_f0",
    "late_fusion",
    "early_concat",
    "clip_frozen",
    "clip_finetune",
)


@dataclass(frozen=True)
class ModelSpec:
    """Hyper-parameters and architecture configuration for a thesis model."""

    key: str
    dir_name: str
    display_name: str
    modality: str
    trainable: bool
    backbone: str = ""
    pretrained: str = ""
    embed_dim: int = 512
    tower_dim: int = 512
    hidden_dim: int = 1024
    dropout: float = 0.2
    gem_p: float = 3.0
    max_len: int = 128
    text_prefix: str = ""
    freeze_layers: int = 0
    freeze_stages: int = 0
    unfreeze_vision_blocks: int = 0
    unfreeze_text_layers: int = 0
    epochs: int = 15
    effective_batch: int = 64
    micro_batch: int = 64
    eval_batch: int = 64
    lr_backbone: float = 1e-5
    lr_head: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    grad_clip: float = 1.0
    arc_s: float = 30.0
    arc_m: float = 0.50

    def fingerprint_dict(self) -> Dict[str, Any]:
        """Return portable hyper-parameters included in resume fingerprints."""
        data = asdict(self)
        data["seed"] = SEED
        data["image_short_side"] = IMAGE_SHORT_SIDE
        data["image_train_size"] = IMAGE_TRAIN_SIZE
        data["thresholds"] = list(THRESHOLDS)
        data["top_k_matches"] = TOP_K_MATCHES
        return data


MODEL_SPECS: Dict[str, ModelSpec] = {
    "e5_large": ModelSpec(
        key="e5_large",
        dir_name="E5-Large",
        display_name="multilingual-E5-large + ArcFace",
        modality="text",
        trainable=True,
        backbone="intfloat/multilingual-e5-large",
        embed_dim=512,
        max_len=128,
        text_prefix="query: ",
        freeze_layers=18,
        epochs=15,
        effective_batch=64,
        micro_batch=32,
        eval_batch=64,
        lr_backbone=1e-5,
        lr_head=1e-4,
    ),
    "nfnet_f0": ModelSpec(
        key="nfnet_f0",
        dir_name="NFNet-F0",
        display_name="NFNet-F0 + GeM + ArcFace",
        modality="image",
        trainable=True,
        backbone="dm_nfnet_f0",
        embed_dim=512,
        gem_p=3.0,
        freeze_stages=2,
        epochs=15,
        effective_batch=64,
        micro_batch=32,
        eval_batch=64,
        lr_backbone=1e-5,
        lr_head=1e-4,
    ),
    "late_fusion": ModelSpec(
        key="late_fusion",
        dir_name="LateFusion",
        display_name="NFNet-F0 + E5 (Late Fusion)",
        modality="multimodal",
        trainable=False,
        embed_dim=1024,
        epochs=0,
        effective_batch=64,
        micro_batch=64,
        eval_batch=256,
        lr_backbone=0.0,
        lr_head=0.0,
    ),
    "early_concat": ModelSpec(
        key="early_concat",
        dir_name="EarlyConcat",
        display_name="NFNet-F0 + E5 (Early Concat MLP + ArcFace)",
        modality="multimodal",
        trainable=True,
        embed_dim=512,
        hidden_dim=1024,
        dropout=0.2,
        epochs=15,
        effective_batch=64,
        micro_batch=64,
        eval_batch=256,
        lr_backbone=0.0,
        lr_head=1e-4,
    ),
    "clip_frozen": ModelSpec(
        key="clip_frozen",
        dir_name="CLIP-Frozen",
        display_name="OpenCLIP XLM-R ViT-B/32 (Frozen + kNN)",
        modality="multimodal",
        trainable=False,
        backbone="xlm-roberta-base-ViT-B-32",
        pretrained="laion5b_s13b_b90k",
        embed_dim=1024,
        tower_dim=512,
        max_len=77,
        epochs=0,
        effective_batch=64,
        micro_batch=64,
        eval_batch=64,
        lr_backbone=0.0,
        lr_head=0.0,
    ),
    "clip_finetune": ModelSpec(
        key="clip_finetune",
        dir_name="CLIP",
        display_name="OpenCLIP XLM-R ViT-B/32 (Fine-tuned + ArcFace)",
        modality="multimodal",
        trainable=True,
        backbone="xlm-roberta-base-ViT-B-32",
        pretrained="laion5b_s13b_b90k",
        embed_dim=512,
        tower_dim=512,
        hidden_dim=1024,
        dropout=0.2,
        max_len=77,
        unfreeze_vision_blocks=4,
        unfreeze_text_layers=4,
        epochs=15,
        effective_batch=64,
        micro_batch=64,
        eval_batch=64,
        lr_backbone=1e-5,
        lr_head=1e-4,
    ),
}


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved runtime directories for data, outputs, local cache, and pretrained weights."""

    raw_dir: Path
    data_dir: Path
    results_dir: Path
    pretrained_dir: Path
    work_dir: Path
    device: str

    @property
    def splits_dir(self) -> Path:
        return self.data_dir / "splits"

    @property
    def images_zip(self) -> Path:
        local = self.work_dir / "images.zip"
        if local.exists():
            return local
        return self.data_dir / "images.zip"

    def model_root(self, model_key: str) -> Path:
        return self.results_dir / MODEL_SPECS[model_key].dir_name

    def smoke_root(self, model_key: str) -> Path:
        return self.results_dir / "smoke" / MODEL_SPECS[model_key].dir_name


def get_paths() -> RuntimePaths:
    """Resolve runtime paths from environment variables with repository-local defaults."""
    repo_root = Path(__file__).resolve().parent.parent
    raw_dir = Path(os.environ.get("SHOPEE_RAW", str(repo_root / "data" / "raw")))
    data_dir = Path(os.environ.get("SHOPEE_DATA", str(repo_root / "data" / "processed")))
    results_dir = Path(os.environ.get("SHOPEE_RESULTS", str(repo_root / "result")))
    pretrained_dir = Path(os.environ.get("SHOPEE_PRETRAINED", str(repo_root / "pretrained")))
    work_dir = Path(os.environ.get("SHOPEE_WORK", str(data_dir)))
    device = os.environ.get("SHOPEE_DEVICE", "auto")
    return RuntimePaths(
        raw_dir=raw_dir,
        data_dir=data_dir,
        results_dir=results_dir,
        pretrained_dir=pretrained_dir,
        work_dir=work_dir,
        device=device,
    )


def get_spec(model_key: str) -> ModelSpec:
    """Look up ModelSpec by key (accepts either key or dir_name)."""
    if model_key in MODEL_SPECS:
        return MODEL_SPECS[model_key]
    for spec in MODEL_SPECS.values():
        if spec.dir_name.lower() == model_key.lower():
            return spec
    raise KeyError(f"Unknown model '{model_key}'. Valid keys: {list(MODEL_SPECS)}")


def default_num_workers() -> int:
    """Choose a Colab-safe DataLoader worker count without over-subscribing 2-vCPU VMs."""
    override = os.environ.get("SHOPEE_NUM_WORKERS")
    if override is not None:
        return max(0, int(override))
    if os.name == "nt":
        return 0
    return min(4, max(2, os.cpu_count() or 2))

