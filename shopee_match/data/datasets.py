"""PyTorch datasets and collators reading split CSVs and lazy per-worker ZIP images."""

from __future__ import annotations

import csv
import io
import os
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_split_rows(csv_path: Path) -> List[Dict[str, str]]:
    """Read a prepared split CSV into a list of row dicts."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class _ZipImageMixin:
    """Lazy per-worker ZipFile handle safe under fork and spawn multiprocessing."""

    def __init__(self, archive_path: Path):
        self.archive_path = str(archive_path)
        self._zip: Optional[zipfile.ZipFile] = None
        self._pid: Optional[int] = None

    def _read_rgb(self, member: str) -> Image.Image:
        pid = os.getpid()
        if self._zip is None or self._pid != pid:
            if self._zip is not None:
                try:
                    self._zip.close()
                except Exception:
                    pass
            self._zip = zipfile.ZipFile(self.archive_path, "r")
            self._pid = pid
        raw = self._zip.read(member)
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_zip"] = None
        state["_pid"] = None
        return state

    def close(self) -> None:
        if self._zip is not None:
            try:
                self._zip.close()
            finally:
                self._zip = None
                self._pid = None


class TextDataset(Dataset):
    """Product title dataset for E5-large (supports dynamic batch padding via TextCollator)."""

    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        label_map: Optional[Dict[str, int]] = None,
        prefix: str = "query: ",
    ):
        self.rows = list(rows)
        self.label_map = label_map
        self.prefix = prefix

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[int(idx)]
        item: Dict[str, Any] = {"text": self.prefix + row["title"]}
        if self.label_map is not None:
            item["label"] = self.label_map[row["label_group"]]
        return item


class TextCollator:
    """Tokenize and dynamically pad a batch of titles to the longest item (capped at max_len)."""

    def __init__(self, tokenizer: Any, max_len: int = 128):
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        out = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if "label" in batch[0]:
            out["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return out


class ImageDataset(_ZipImageMixin, Dataset):
    """Image dataset backed by packed images.zip for NFNet-F0."""

    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        archive_path: Path,
        transform: Callable[[Image.Image], torch.Tensor],
        label_map: Optional[Dict[str, int]] = None,
    ):
        _ZipImageMixin.__init__(self, archive_path)
        self.rows = list(rows)
        self.transform = transform
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[int(idx)]
        im = self._read_rgb(row["zip_member"])
        item: Dict[str, Any] = {"image": self.transform(im)}
        if self.label_map is not None:
            item["label"] = self.label_map[row["label_group"]]
        return item


class MultiModalDataset(_ZipImageMixin, Dataset):
    """Paired (image, title) dataset for OpenCLIP frozen and fine-tuned runs."""

    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        archive_path: Path,
        transform: Callable[[Image.Image], torch.Tensor],
        label_map: Optional[Dict[str, int]] = None,
    ):
        _ZipImageMixin.__init__(self, archive_path)
        self.rows = list(rows)
        self.transform = transform
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[int(idx)]
        im = self._read_rgb(row["zip_member"])
        item: Dict[str, Any] = {
            "image": self.transform(im),
            "text": row["title"],
        }
        if self.label_map is not None:
            item["label"] = self.label_map[row["label_group"]]
        return item


class ClipCollator:
    """Batch image tensors and tokenize titles using an OpenCLIP tokenizer."""

    def __init__(self, tokenizer: Any, context_length: int = 77):
        self.tokenizer = tokenizer
        self.context_length = context_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        images = torch.stack([b["image"] for b in batch], dim=0)
        texts = [b["text"] for b in batch]
        try:
            tokens = self.tokenizer(texts, context_length=self.context_length)
        except TypeError:
            tokens = self.tokenizer(texts)
        out = {"image": images, "text_tokens": tokens}
        if "label" in batch[0]:
            out["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return out


class EmbeddingPairDataset(Dataset):
    """Dataset of cached (img_emb, txt_emb) pairs for Early Concat MLP training & encoding."""

    def __init__(
        self,
        img_emb: np.ndarray,
        txt_emb: np.ndarray,
        rows: Optional[Sequence[Dict[str, str]]] = None,
        label_map: Optional[Dict[str, int]] = None,
    ):
        assert len(img_emb) == len(txt_emb), "Image and text embedding counts must match"
        self.img_emb = np.asarray(img_emb, dtype=np.float32)
        self.txt_emb = np.asarray(txt_emb, dtype=np.float32)
        self.rows = list(rows) if rows is not None else None
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.img_emb)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        i = int(idx)
        concat = np.concatenate([self.img_emb[i], self.txt_emb[i]], axis=0)
        item: Dict[str, Any] = {"features": torch.from_numpy(concat.copy())}
        if self.label_map is not None and self.rows is not None:
            item["label"] = self.label_map[self.rows[i]["label_group"]]
        return item

