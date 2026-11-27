"""Group-aware stratified 70/10/20 data preparation and 256px short-side ZIP packing."""

from __future__ import annotations

import csv
import io
import json
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps

from shopee_match.config import (
    IMAGE_JPEG_QUALITY,
    IMAGE_SHORT_SIDE,
    SEED,
    SPLIT_RATIOS,
    RuntimePaths,
)
from shopee_match.utils.io import read_json, write_json

SPLIT_FIELDS = [
    "posting_id",
    "image",
    "image_phash",
    "title",
    "label_group",
    "source",
    "zip_member",
]

BUCKET_ORDER = ["1", "2", "3", "4-5", "6-10", "11+"]


def size_bucket(count: int) -> str:
    """Map product group size into discrete stratification buckets."""
    if count <= 1:
        return "1"
    if count == 2:
        return "2"
    if count == 3:
        return "3"
    if count <= 5:
        return "4-5"
    if count <= 10:
        return "6-10"
    return "11+"


def _collapse_rare_buckets(group_to_bucket: Dict[str, str], min_count: int = 5) -> Dict[str, str]:
    """Merge buckets having fewer than `min_count` groups into an adjacent bucket."""
    counts = Counter(group_to_bucket.values())
    active = [b for b in BUCKET_ORDER if counts[b] > 0]
    remap = {b: b for b in active}
    while len(active) > 1:
        counts = Counter(remap[b] for b in group_to_bucket.values())
        rare = [b for b in active if counts[b] < min_count]
        if not rare:
            break
        target = rare[0]
        idx = active.index(target)
        neighbor = active[idx + 1] if idx == 0 else active[idx - 1]
        for k, v in list(remap.items()):
            if v == target:
                remap[k] = neighbor
        active.remove(target)
    return {g: remap[b] for g, b in group_to_bucket.items()}


def _sort_group_key(group_id: str) -> Tuple[int, Any]:
    return (0, int(group_id)) if group_id.isdigit() else (1, group_id)


def _allocate_counts(n: int, ratios: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Split n into (n_train, n_val, n_test) using largest-remainder rounding."""
    if n < 3:
        return n, 0, 0
    raw = [n * r for r in ratios]
    floored = [int(x) for x in raw]
    rem = n - sum(floored)
    order = sorted(range(3), key=lambda i: raw[i] - floored[i], reverse=True)
    for idx in order[:rem]:
        floored[idx] += 1
    if floored[1] == 0:
        floored[0] -= 1
        floored[1] += 1
    if floored[2] == 0:
        floored[0] -= 1
        floored[2] += 1
    assert sum(floored) == n
    return floored[0], floored[1], floored[2]


def stratified_group_split(
    rows: List[Dict[str, str]],
    ratios: Tuple[float, float, float] = SPLIT_RATIOS,
    seed: int = SEED,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]], Dict[str, Any]]:
    """Split rows into train/val/test preserving label_group integrity and group-size distribution."""
    groups_map: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups_map[str(row["label_group"])].append(row)

    raw_buckets = {g: size_bucket(len(items)) for g, items in groups_map.items()}
    strat_buckets = _collapse_rare_buckets(raw_buckets, min_count=5)

    bucket_groups: Dict[str, List[str]] = defaultdict(list)
    for g, b in strat_buckets.items():
        bucket_groups[b].append(g)

    rng = random.Random(seed)
    split_groups: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for bucket in sorted(bucket_groups.keys()):
        gids = sorted(bucket_groups[bucket], key=_sort_group_key)
        rng.shuffle(gids)
        n_tr, n_va, _ = _allocate_counts(len(gids), ratios)
        split_groups["train"].update(gids[:n_tr])
        split_groups["val"].update(gids[n_tr : n_tr + n_va])
        split_groups["test"].update(gids[n_tr + n_va :])

    assert split_groups["train"].isdisjoint(split_groups["val"])
    assert split_groups["train"].isdisjoint(split_groups["test"])
    assert split_groups["val"].isdisjoint(split_groups["test"])

    train_rows = [r for r in rows if str(r["label_group"]) in split_groups["train"]]
    val_rows = [r for r in rows if str(r["label_group"]) in split_groups["val"]]
    test_rows = [r for r in rows if str(r["label_group"]) in split_groups["test"]]
    info = {
        "bucket_counts_raw": dict(Counter(raw_buckets.values())),
        "bucket_counts_strat": dict(Counter(strat_buckets.values())),
    }
    return train_rows, val_rows, test_rows, info


def _resolve_image_dir(raw_dir: Path, name: str, work_dir: Path) -> Path:
    """Use raw_dir/<name>/ if present; otherwise extract raw_dir/<name>.zip to local work_dir (flattened)."""
    folder = raw_dir / name
    if folder.is_dir():
        return folder
    zip_path = raw_dir / f"{name}.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Neither folder {folder} nor archive {zip_path} exists")
    out = work_dir / "raw_extracted" / name
    marker = out / ".extracted"
    if marker.exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} -> {out} ...", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            base = Path(info.filename).name
            if info.is_dir() or not base or "__MACOSX" in info.filename or base.startswith("."):
                continue
            with zf.open(info) as src, open(out / base, "wb") as dst:
                shutil.copyfileobj(src, dst)
    marker.write_text("ok", encoding="utf-8")
    return out


def _build_file_index(folder: Path) -> Dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing raw image directory: {folder}")
    return {p.name.lower(): p for p in folder.iterdir() if p.is_file()}


def _load_source_csv(csv_path: Path, img_dir: Path, source: str) -> Tuple[List[Dict[str, str]], Dict[str, Path]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing raw CSV: {csv_path}")
    file_index = _build_file_index(img_dir)
    rows: List[Dict[str, str]] = []
    member_to_src: Dict[str, Path] = {}
    used_members: Dict[str, Path] = {}
    missing: List[str] = []

    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            img_name = str(raw["image"]).strip()
            src_path = file_index.get(img_name.lower())
            if src_path is None:
                missing.append(img_name)
                continue
            candidate = f"{source}/{Path(img_name).stem}.jpg"
            if candidate in used_members and used_members[candidate] != src_path:
                candidate = f"{source}/{img_name}.jpg"
            used_members[candidate] = src_path
            member_to_src[candidate] = src_path
            rows.append(
                {
                    "posting_id": str(raw["posting_id"]).strip(),
                    "image": img_name,
                    "image_phash": str(raw.get("image_phash", "")).strip(),
                    "title": str(raw["title"]).strip(),
                    "label_group": str(raw["label_group"]).strip(),
                    "source": source,
                    "zip_member": candidate,
                }
            )
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing under {img_dir}, sample: {missing[:5]}")
    return rows, member_to_src


def _write_csv(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _split_stats(rows: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    counts = Counter(r["label_group"] for r in rows)
    sizes = list(counts.values())
    buckets = Counter(size_bucket(s) for s in sizes)
    return {
        "rows": len(rows),
        "groups": len(counts),
        "size_min": min(sizes) if sizes else 0,
        "size_mean": round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
        "size_max": max(sizes) if sizes else 0,
        "buckets": {b: buckets.get(b, 0) for b in BUCKET_ORDER},
    }


def _encode_resized_jpeg(item: Tuple[str, Path], short_side: int, quality: int) -> Tuple[str, bytes]:
    member, src_path = item
    with Image.open(src_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        min_dim = min(w, h)
        if min_dim != short_side:
            scale = short_side / float(min_dim)
            new_w = max(short_side, int(round(w * scale)))
            new_h = max(short_side, int(round(h * scale)))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return member, buf.getvalue()


def _pack_images_zip(member_to_src: Dict[str, Path], zip_path: Path, short_side: int, quality: int) -> Dict[str, Any]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_name(f"{zip_path.name}.tmp.{os.getpid()}")
    items = sorted(member_to_src.items(), key=lambda kv: kv[0])
    workers = min(8, max(2, os.cpu_count() or 2))

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, (member, data) in enumerate(
                pool.map(lambda it: _encode_resized_jpeg(it, short_side, quality), items),
                start=1,
            ):
                info = zipfile.ZipInfo(member, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED
                zf.writestr(info, data)
                if idx % 2000 == 0 or idx == len(items):
                    print(f"  Packed {idx:,}/{len(items):,} resized images", flush=True)

    os.replace(tmp_zip, zip_path)
    return {"unique_images": len(items), "bytes": zip_path.stat().st_size, "short_side": short_side}


def verify_prepared(data_dir: Path) -> bool:
    """Quick structural verification that prepared splits and images.zip exist."""
    ready = data_dir / "READY.json"
    if not ready.exists():
        return False
    required = [
        data_dir / "splits" / "train.csv",
        data_dir / "splits" / "val.csv",
        data_dir / "splits" / "test_en.csv",
        data_dir / "splits" / "test_vi.csv",
        data_dir / "splits" / "label_map.json",
        data_dir / "splits" / "split_summary.json",
        data_dir / "images.zip",
    ]
    return all(p.is_file() and p.stat().st_size > 0 for p in required)


def prepare_dataset(paths: RuntimePaths, force: bool = False, skip_zip: bool = False) -> Dict[str, Any]:
    """Run deterministic 70/10/20 group-aware split per language and pack resized images.zip."""
    if not force and verify_prepared(paths.data_dir):
        print(f"Prepared dataset already ready at {paths.data_dir}; skipping.", flush=True)
        return read_json(paths.data_dir / "splits" / "split_summary.json")

    print(f"Loading raw data from {paths.raw_dir} ...", flush=True)
    en_dir = _resolve_image_dir(paths.raw_dir, "english", paths.work_dir)
    vi_dir = _resolve_image_dir(paths.raw_dir, "vietnamese", paths.work_dir)
    en_rows, en_imgs = _load_source_csv(paths.raw_dir / "english.csv", en_dir, "en")
    vi_rows, vi_imgs = _load_source_csv(paths.raw_dir / "vietnamese.csv", vi_dir, "vi")

    en_groups = {r["label_group"] for r in en_rows}
    vi_groups = {r["label_group"] for r in vi_rows}
    assert en_groups.isdisjoint(vi_groups), "English and Vietnamese label_groups must be disjoint!"

    en_tr, en_va, en_te, en_info = stratified_group_split(en_rows, SPLIT_RATIOS, seed=SEED)
    vi_tr, vi_va, vi_te, vi_info = stratified_group_split(vi_rows, SPLIT_RATIOS, seed=SEED + 1)

    # Put VI rows before EN rows alongside UTF-8 BOM so Drive/Excel sniffers detect UTF-8 in the first KB.
    train_rows = vi_tr + en_tr
    val_rows = vi_va + en_va
    test_en_rows = en_te
    test_vi_rows = vi_te

    g_train = {r["label_group"] for r in train_rows}
    g_val = {r["label_group"] for r in val_rows}
    g_te_en = {r["label_group"] for r in test_en_rows}
    g_te_vi = {r["label_group"] for r in test_vi_rows}
    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_te_en)
    assert g_train.isdisjoint(g_te_vi)
    assert g_val.isdisjoint(g_te_en)
    assert g_val.isdisjoint(g_te_vi)
    assert g_te_en.isdisjoint(g_te_vi)

    splits_dir = paths.splits_dir
    _write_csv(splits_dir / "train.csv", train_rows)
    _write_csv(splits_dir / "val.csv", val_rows)
    _write_csv(splits_dir / "test_en.csv", test_en_rows)
    _write_csv(splits_dir / "test_vi.csv", test_vi_rows)

    sorted_train_groups = sorted(g_train, key=_sort_group_key)
    label_map = {g: idx for idx, g in enumerate(sorted_train_groups)}
    write_json(splits_dir / "label_map.json", label_map)

    zip_info: Optional[Dict[str, Any]] = None
    summary_path = splits_dir / "split_summary.json"
    if not skip_zip:
        all_imgs = {**en_imgs, **vi_imgs}
        print(f"Packing {len(all_imgs):,} unique images (short side={IMAGE_SHORT_SIDE}px) ...", flush=True)
        zip_info = _pack_images_zip(all_imgs, paths.data_dir / "images.zip", IMAGE_SHORT_SIDE, IMAGE_JPEG_QUALITY)
    elif summary_path.exists():
        zip_info = read_json(summary_path).get("images_zip")

    summary = {
        "seed": SEED,
        "ratios": list(SPLIT_RATIOS),
        "raw": {
            "english": _split_stats(en_rows),
            "vietnamese": _split_stats(vi_rows),
            "total_rows": len(en_rows) + len(vi_rows),
            "total_groups": len(en_groups) + len(vi_groups),
        },
        "splits": {
            "train": _split_stats(train_rows),
            "train_en": _split_stats(en_tr),
            "train_vi": _split_stats(vi_tr),
            "val": _split_stats(val_rows),
            "val_en": _split_stats(en_va),
            "val_vi": _split_stats(vi_va),
            "test_en": _split_stats(test_en_rows),
            "test_vi": _split_stats(test_vi_rows),
        },
        "stratification": {"en": en_info, "vi": vi_info},
        "num_train_classes": len(label_map),
        "zero_group_leakage": True,
        "images_zip": zip_info,
    }
    write_json(splits_dir / "split_summary.json", summary)
    if not skip_zip:
        write_json(paths.data_dir / "READY.json", {"status": "ready", "seed": SEED, "num_classes": len(label_map)})
    print(f"Prepared splits at {splits_dir}", flush=True)
    return summary

