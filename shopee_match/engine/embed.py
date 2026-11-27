"""Cached, resumable embedding extraction for all 6 thesis models."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from shopee_match.config import ModelSpec, RuntimePaths, default_num_workers, get_spec
from shopee_match.data.datasets import load_split_rows
from shopee_match.engine.factory import build_dataset, build_model_bundle, resolve_device
from shopee_match.engine.retrieval import fuse_weighted_concat, l2_normalize
from shopee_match.models.layers import load_trainable_state_dict, move_batch_to_device
from shopee_match.utils.io import compute_fingerprint, progress, read_json, write_json


def _emb_dir(paths: RuntimePaths, model_key: str) -> Path:
    return paths.model_root(model_key) / "run" / "embeddings"


def _meta_matches(meta_path: Path, expected_fp: str, expected_rows: int) -> bool:
    if not meta_path.exists():
        return False
    meta = read_json(meta_path)
    return meta.get("fingerprint") == expected_fp and meta.get("num_rows") == expected_rows


def _load_best_checkpoint(model: Any, spec: ModelSpec, ckpt_path: Path, expected_fp: str) -> None:
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing trained checkpoint {ckpt_path} for '{spec.key}'. Train {spec.dir_name} first."
        )
    saved = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if saved.get("fingerprint") != expected_fp:
        raise RuntimeError(
            f"Checkpoint fingerprint mismatch at {ckpt_path}. Re-train '{spec.key}' on the current split/config."
        )
    load_trainable_state_dict(model, saved["model"], skip_prefixes=("arc_head.",))


def _encode_loader(
    model: Any,
    ds: Any,
    collate_fn: Any,
    batch_size: int,
    device: torch.device,
    use_workers: bool,
    towers_only: bool = False,
) -> Tuple[Any, float]:
    num_workers = default_num_workers() if use_workers and len(ds) > batch_size else 0
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    model.eval()
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    chunks_a: List[np.ndarray] = []
    chunks_b: List[np.ndarray] = []
    with torch.inference_mode():
        for batch in dl:
            batch = move_batch_to_device(batch, device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if towers_only:
                    va, vb = model.encode_towers(batch)
                    chunks_a.append(va.float().cpu().numpy())
                    chunks_b.append(vb.float().cpu().numpy())
                else:
                    emb = model.encode_batch(batch)
                    chunks_a.append(emb.float().cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_sample = elapsed_ms / max(1, len(ds))

    if hasattr(ds, "close"):
        ds.close()

    if towers_only:
        return (
            l2_normalize(np.vstack(chunks_a).astype(np.float32)),
            l2_normalize(np.vstack(chunks_b).astype(np.float32)),
        ), ms_per_sample
    return l2_normalize(np.vstack(chunks_a).astype(np.float32)), ms_per_sample


def load_cached_embedding(paths: RuntimePaths, model_key: str, split_name: str) -> np.ndarray:
    """Load a previously cached split embedding matrix."""
    npy_path = _emb_dir(paths, model_key) / f"{split_name}.npy"
    if not npy_path.exists():
        raise FileNotFoundError(f"Missing cached embedding: {npy_path}")
    return np.load(npy_path).astype(np.float32)


def ensure_split_embeddings(
    model_key: str,
    split_names: Sequence[str],
    paths: RuntimePaths,
    force: bool = False,
) -> Dict[str, Any]:
    """Ensure embeddings for requested splits are extracted and cached on disk."""
    spec = get_spec(model_key)
    splits_dir = paths.splits_dir
    fp = compute_fingerprint(splits_dir, spec)
    emb_dir = _emb_dir(paths, model_key)
    emb_dir.mkdir(parents=True, exist_ok=True)
    model_root = paths.model_root(model_key)

    if model_key == "late_fusion":
        ensure_split_embeddings("e5_large", split_names, paths, force=False)
        ensure_split_embeddings("nfnet_f0", split_names, paths, force=False)
        alpha = 0.5
        res_path = model_root / "run" / "result.json"
        if res_path.exists():
            res = read_json(res_path)
            if res.get("fingerprint") == fp and "best_alpha" in res:
                alpha = float(res["best_alpha"])

        e5_timings_path = _emb_dir(paths, "e5_large") / "timings.json"
        nf_timings_path = _emb_dir(paths, "nfnet_f0") / "timings.json"
        e5_timings = read_json(e5_timings_path) if e5_timings_path.exists() else {}
        nf_timings = read_json(nf_timings_path) if nf_timings_path.exists() else {}

        timings: Dict[str, float] = {}
        for split in split_names:
            rows = load_split_rows(splits_dir / f"{split}.csv")
            npy_path = emb_dir / f"{split}.npy"
            meta_path = emb_dir / f"{split}.meta.json"
            if force or not npy_path.exists() or not _meta_matches(meta_path, fp, len(rows)):
                img_emb = load_cached_embedding(paths, "nfnet_f0", split)
                txt_emb = load_cached_embedding(paths, "e5_large", split)
                fused = fuse_weighted_concat(img_emb, txt_emb, alpha=alpha)
                np.save(npy_path, fused)
                write_json(meta_path, {"fingerprint": fp, "num_rows": len(rows), "alpha": alpha, "dim": fused.shape[1]})
            timings[split] = float(e5_timings.get(split, 0.0)) + float(nf_timings.get(split, 0.0))
        write_json(emb_dir / "timings.json", timings)
        return {"model": model_key, "splits": list(split_names), "timings_ms_per_sample": timings}

    if model_key == "early_concat":
        ensure_split_embeddings("e5_large", split_names, paths, force=False)
        ensure_split_embeddings("nfnet_f0", split_names, paths, force=False)

    missing_splits: List[str] = []
    for split in split_names:
        rows = load_split_rows(splits_dir / f"{split}.csv")
        if model_key == "clip_frozen":
            ok = (
                (emb_dir / f"{split}.npy").exists()
                and (emb_dir / f"{split}_img.npy").exists()
                and (emb_dir / f"{split}_txt.npy").exists()
                and _meta_matches(emb_dir / f"{split}.meta.json", fp, len(rows))
            )
        else:
            ok = (emb_dir / f"{split}.npy").exists() and _meta_matches(
                emb_dir / f"{split}.meta.json", fp, len(rows)
            )
        if force or not ok:
            missing_splits.append(split)

    timings_path = emb_dir / "timings.json"
    timings: Dict[str, float] = read_json(timings_path) if timings_path.exists() else {}
    if not missing_splits:
        print(f"[{spec.dir_name}] All requested embeddings already cached.", flush=True)
        return {"model": model_key, "splits": list(split_names), "timings_ms_per_sample": timings}

    device = resolve_device(paths)
    label_map = read_json(splits_dir / "label_map.json")
    bundle = build_model_bundle(spec, num_classes=len(label_map), paths=paths, pretrained=True)
    if spec.trainable:
        ckpt_path = model_root / "run" / "best.pt"
        _load_best_checkpoint(bundle.model, spec, ckpt_path, fp)
    bundle.model = bundle.model.to(device)

    use_workers = spec.modality in ("image", "multimodal") and spec.key != "early_concat"
    for split in missing_splits:
        progress(model_root, stage="encoding", split=split)
        rows = load_split_rows(splits_dir / f"{split}.csv")
        img_arr = load_cached_embedding(paths, "nfnet_f0", split) if model_key == "early_concat" else None
        txt_arr = load_cached_embedding(paths, "e5_large", split) if model_key == "early_concat" else None
        ds = build_dataset(
            spec=spec,
            rows=rows,
            bundle=bundle,
            is_train=False,
            paths=paths,
            img_emb=img_arr,
            txt_emb=txt_arr,
        )
        if model_key == "clip_frozen":
            (v_img, v_txt), ms = _encode_loader(
                bundle.model, ds, bundle.collate_fn, spec.eval_batch, device, use_workers, towers_only=True
            )
            np.save(emb_dir / f"{split}_img.npy", v_img)
            np.save(emb_dir / f"{split}_txt.npy", v_txt)
            fused = fuse_weighted_concat(v_img, v_txt, alpha=0.5)
            np.save(emb_dir / f"{split}.npy", fused)
            write_json(meta_path := emb_dir / f"{split}.meta.json", {"fingerprint": fp, "num_rows": len(rows), "dim": fused.shape[1]})
        else:
            arr, ms = _encode_loader(
                bundle.model, ds, bundle.collate_fn, spec.eval_batch, device, use_workers, towers_only=False
            )
            np.save(emb_dir / f"{split}.npy", arr)
            write_json(emb_dir / f"{split}.meta.json", {"fingerprint": fp, "num_rows": len(rows), "dim": arr.shape[1]})

        timings[split] = float(ms)
        write_json(timings_path, timings)
        print(f"[{spec.dir_name}] Encoded {split} ({len(rows):,} rows) in {ms:.3f} ms/sample", flush=True)

    return {"model": model_key, "splits": list(split_names), "timings_ms_per_sample": timings}

