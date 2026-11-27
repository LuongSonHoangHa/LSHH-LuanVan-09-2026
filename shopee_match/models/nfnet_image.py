"""M2: NFNet-F0 + GeM Pooling (p=3) + ArcFace."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn

from shopee_match.config import ModelSpec
from shopee_match.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from shopee_match.models.arcface import ArcMarginProduct
from shopee_match.models.layers import GeM, ProjectionHead


class NFNetArcFaceModel(nn.Module):
    """Image branch: dm_nfnet_f0 (freeze stem + stages 0,1) + GeM(p=3) + Projection + ArcFace."""

    def __init__(self, spec: ModelSpec, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            spec.backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        cfg = timm.data.resolve_model_data_config(self.backbone)
        self.image_mean = tuple(float(v) for v in cfg.get("mean", IMAGENET_MEAN))
        self.image_std = tuple(float(v) for v in cfg.get("std", IMAGENET_STD))

        for p in self.backbone.stem.parameters():
            p.requires_grad = False
        for idx, stage in enumerate(self.backbone.stages):
            if idx < spec.freeze_stages:
                for p in stage.parameters():
                    p.requires_grad = False

        self.gem = GeM(p=spec.gem_p, eps=1e-6, learnable=True)
        self.head = ProjectionHead(int(self.backbone.num_features), spec.embed_dim)
        self.arc_head = ArcMarginProduct(spec.embed_dim, num_classes, s=spec.arc_s, m=spec.arc_m)

    def encode_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        feat_map = self.backbone.forward_features(batch["image"])
        pooled = self.gem(feat_map)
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
        head_params = (
            list(self.gem.parameters())
            + list(self.head.parameters())
            + list(self.arc_head.parameters())
        )
        groups: List[Dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": lr_backbone})
        if head_params:
            groups.append({"params": head_params, "lr": lr_head})
        return groups

