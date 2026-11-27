"""Image transforms aligned with NFNet-F0 and OpenCLIP ViT-B/32 normalization."""

from __future__ import annotations

from typing import Tuple

from torchvision import transforms as T

from shopee_match.config import IMAGE_SHORT_SIDE, IMAGE_TRAIN_SIZE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def build_image_transforms(
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    is_train: bool,
    train_size: int = IMAGE_TRAIN_SIZE,
    eval_resize: int = IMAGE_SHORT_SIDE,
    color_jitter: bool = True,
) -> T.Compose:
    """Create training or deterministic evaluation image transform pipeline."""
    interp = T.InterpolationMode.BICUBIC
    if is_train:
        ops = [
            T.RandomResizedCrop(train_size, scale=(0.8, 1.0), interpolation=interp, antialias=True),
            T.RandomHorizontalFlip(p=0.5),
        ]
        if color_jitter:
            ops.append(T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1))
        ops.extend([T.ToTensor(), T.Normalize(mean=mean, std=std)])
        return T.Compose(ops)

    return T.Compose(
        [
            T.Resize(eval_resize, interpolation=interp, antialias=True),
            T.CenterCrop(train_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )

