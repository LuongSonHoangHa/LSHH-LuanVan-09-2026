"""Resumable unified trainer (10-min mid-epoch checkpoints, progress.json, open-set val selection)."""

from __future__ import annotations

import csv
import gc
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from shopee_match.config import (
    HEARTBEAT_SECONDS,
    LATE_FUSION_ALPHAS,
    SAVE_SECONDS,
    SEED,
    THRESHOLDS,
    TOP_K_MATCHES,
    ModelSpec,
    RuntimePaths,
    default_num_workers,
    get_spec,
)
from shopee_match.data.datasets import load_split_rows
from shopee_match.engine.embed import ensure_split_embeddings, load_cached_embedding
from shopee_match.engine.factory import build_dataset, build_model_bundle, resolve_device
from shopee_match.engine.metrics import (
    evaluate_ranking,
    evaluate_threshold_sweep,
    select_best_threshold,
)
from shopee_match.engine.retrieval import fuse_weighted_concat, l2_normalize
from shopee_match.models.layers import (
    load_trainable_state_dict,
    move_batch_to_device,
    param_counts,
    trainable_state_dict,
)
from shopee_match.utils.io import (
    compute_fingerprint,
    progress,
    read_json,
    torch_save,
    write_json,
    write_runtime_and_experiment,
)
from shopee_match.utils.plots import save_learning_curves, save_threshold_curve
from shopee_match.utils.seed import configure_determinism, restore_rng, rng_state, seed_all


def build_epoch_step_batches(n_samples: int, effective_batch: int, micro_batch: int, epoch: int) -> List[List[List[int]]]:
    """Build deterministic optimizer-step micro-batches ensuring no micro-batch has size 1 (BatchNorm1d safety)."""
    order = np.random.default_rng(SEED + epoch).permutation(n_samples).tolist()
    step_slices: List[List[int]] = [
        order[i : i + effective_batch] for i in range(0, len(order), effective_batch)
    ]
    if len(step_slices) >= 2 and len(step_slices[-1]) == 1:
        step_slices[-2].extend(step_slices.pop())

    steps: List[List[List[int]]] = []
    for chunk in step_slices:
        micros = [chunk[j : j + micro_batch] for j in range(0, len(chunk), micro_batch)]
        if len(micros) >= 2 and len(micros[-1]) == 1:
            moved = micros[-2].pop()
            micros[-1].insert(0, moved)
        steps.append(micros)
    return steps


class _MicroBatchSampler:
    """Yields flat micro-batch index lists starting from `start_step`."""

    def __init__(self, step_batches: Sequence[Sequence[Sequence[int]]], start_step: int = 0):
        self.batches: List[List[int]] = [
            list(mb) for step in step_batches[start_step:] for mb in step
        ]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def _cosine_warmup_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress_ratio = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress_ratio = min(1.0, max(0.0, progress_ratio))
        return 0.5 * (1.0 + math.cos(math.pi * progress_ratio))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _encode_validation(
    model: nn.Module,
    val_ds: Any,
    collate_fn: Any,
    batch_size: int,
    device: torch.device,
    use_workers: bool,
) -> np.ndarray:
    num_workers = default_num_workers() if use_workers and len(val_ds) > batch_size else 0
    dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    model.eval()
    use_amp = device.type == "cuda"
    chunks: List[np.ndarray] = []
    with torch.inference_mode():
        for batch in dl:
            batch = move_batch_to_device(batch, device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                emb = model.encode_batch(batch)
            chunks.append(emb.float().cpu().numpy())
    if hasattr(val_ds, "close"):
        val_ds.close()
    return l2_normalize(np.vstack(chunks).astype(np.float32))


def _save_history_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    fields = list(rows[0].keys())
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _write_sweep_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _improved(curr: Dict[str, float], best: Optional[Dict[str, float]]) -> bool:
    if best is None:
        return True
    return (-curr["val_mean_f1"], -curr["val_map_at_10"]) < (-best["val_mean_f1"], -best["val_map_at_10"])


def _run_non_trainable_model(spec: ModelSpec, paths: RuntimePaths, fp: str) -> Dict[str, Any]:
    """Prepare embeddings and select optimal alpha*/tau* on validation for M3 (LateFusion) & M5 (CLIP-Frozen)."""
    model_root = paths.model_root(spec.key)
    run_dir = model_root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"

    if result_path.exists():
        saved = read_json(result_path)
        if saved.get("fingerprint") == fp:
            ensure_split_embeddings(spec.key, ("val", "test_en", "test_vi"), paths)
            progress(model_root, stage="complete", model=spec.key)
            print(f"[{spec.dir_name}] Already completed; embeddings verified.", flush=True)
            return saved

    write_json(run_dir / "configuration.json", {**spec.fingerprint_dict(), "fingerprint": fp})
    ensure_split_embeddings(spec.key, ("val", "test_en", "test_vi"), paths)

    val_rows = load_split_rows(paths.splits_dir / "val.csv")
    val_groups = [r["label_group"] for r in val_rows]

    if spec.key == "late_fusion":
        img_val = load_cached_embedding(paths, "nfnet_f0", "val")
        txt_val = load_cached_embedding(paths, "e5_large", "val")
    else:
        emb_dir = run_dir / "embeddings"
        img_val = np.load(emb_dir / "val_img.npy").astype(np.float32)
        txt_val = np.load(emb_dir / "val_txt.npy").astype(np.float32)

    best_entry: Optional[Dict[str, Any]] = None
    best_sweep: List[Dict[str, float]] = []
    best_fused_val: Optional[np.ndarray] = None

    for alpha in LATE_FUSION_ALPHAS:
        fused_val = fuse_weighted_concat(img_val, txt_val, alpha=alpha)
        sweep = evaluate_threshold_sweep(
            fused_val, fused_val, val_groups, THRESHOLDS, top_k=TOP_K_MATCHES
        )
        top_row = select_best_threshold(sweep)
        ranking = evaluate_ranking(fused_val, fused_val, val_groups, ks=(1, 5, 10))
        candidate = {
            "alpha": float(alpha),
            "val_best_tau": float(top_row["threshold"]),
            "val_mean_f1": float(top_row["mean_f1"]),
            "val_precision": float(top_row["mean_precision"]),
            "val_recall": float(top_row["mean_recall"]),
            "val_recall_at_1": float(ranking["recall@1"]),
            "val_map_at_10": float(ranking["map@10"]),
        }
        if best_entry is None or (candidate["val_mean_f1"], candidate["val_map_at_10"]) > (
            best_entry["val_mean_f1"],
            best_entry["val_map_at_10"],
        ):
            best_entry = candidate
            best_sweep = sweep
            best_fused_val = fused_val

    assert best_entry is not None and best_fused_val is not None
    best_alpha = best_entry["alpha"]

    # Re-write fused embeddings using the validation-selected alpha*
    emb_dir = run_dir / "embeddings"
    if spec.key == "late_fusion":
        for split in ("val", "test_en", "test_vi"):
            img_s = load_cached_embedding(paths, "nfnet_f0", split)
            txt_s = load_cached_embedding(paths, "e5_large", split)
            np.save(emb_dir / f"{split}.npy", fuse_weighted_concat(img_s, txt_s, alpha=best_alpha))
            write_json(
                emb_dir / f"{split}.meta.json",
                {"fingerprint": fp, "num_rows": len(img_s), "alpha": best_alpha, "dim": img_s.shape[1] + txt_s.shape[1]},
            )
    else:
        for split in ("val", "test_en", "test_vi"):
            img_s = np.load(emb_dir / f"{split}_img.npy").astype(np.float32)
            txt_s = np.load(emb_dir / f"{split}_txt.npy").astype(np.float32)
            np.save(emb_dir / f"{split}.npy", fuse_weighted_concat(img_s, txt_s, alpha=best_alpha))
            write_json(
                emb_dir / f"{split}.meta.json",
                {"fingerprint": fp, "num_rows": len(img_s), "alpha": best_alpha, "dim": img_s.shape[1] + txt_s.shape[1]},
            )

    _write_sweep_csv(best_sweep, run_dir / "val_threshold_sweep.csv")
    save_threshold_curve(
        best_sweep,
        best_entry["val_best_tau"],
        run_dir / "val_threshold_sweep.png",
        title=f"{spec.display_name} — Val Sweep (alpha*={best_alpha:.2f})",
    )
    result = {
        "model": spec.key,
        "dir_name": spec.dir_name,
        "display_name": spec.display_name,
        "seed": SEED,
        "fingerprint": fp,
        "status": "complete",
        "best_epoch": None,
        "best_alpha": best_alpha,
        "best_val_tau": best_entry["val_best_tau"],
        "validation": best_entry,
    }
    write_json(result_path, result)
    progress(model_root, stage="validation_complete", model=spec.key, val_mean_f1=best_entry["val_mean_f1"])
    print(
        f"[{spec.dir_name}] Val complete: alpha*={best_alpha:.2f}, tau*={best_entry['val_best_tau']:.2f}, "
        f"val Mean F1={best_entry['val_mean_f1']:.4f}",
        flush=True,
    )
    return result


def train_model(model_key: str, paths: RuntimePaths) -> Dict[str, Any]:
    """Run (or resume) training for a model and extract cached embeddings for val/test."""
    spec = get_spec(model_key)
    splits_dir = paths.splits_dir
    fp = compute_fingerprint(splits_dir, spec)
    device = resolve_device(paths)
    configure_determinism()

    model_root = paths.model_root(model_key)
    run_dir = model_root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"

    from shopee_match.utils.io import writer_lock

    with writer_lock(model_root):
        write_runtime_and_experiment(model_root, spec, fp, str(device), SEED)
        progress(model_root, stage="initializing", model=spec.key)

        if not spec.trainable:
            return _run_non_trainable_model(spec, paths, fp)

        if result_path.exists():
            saved_res = read_json(result_path)
            if saved_res.get("fingerprint") != fp:
                raise RuntimeError("Result fingerprint mismatch; remove or switch results folder.")
            print(f"[{spec.dir_name}] Training already finished (best epoch {saved_res['best_epoch']}).", flush=True)
            splits_to_cache = ("train", "val", "test_en", "test_vi") if spec.key in ("e5_large", "nfnet_f0") else ("val", "test_en", "test_vi")
            ensure_split_embeddings(spec.key, splits_to_cache, paths)
            progress(model_root, stage="validation_complete", model=spec.key, best_epoch=saved_res["best_epoch"])
            return saved_res

        if spec.key == "early_concat":
            ensure_split_embeddings("e5_large", ("train", "val", "test_en", "test_vi"), paths)
            ensure_split_embeddings("nfnet_f0", ("train", "val", "test_en", "test_vi"), paths)

        train_rows = load_split_rows(splits_dir / "train.csv")
        val_rows = load_split_rows(splits_dir / "val.csv")
        val_groups = [r["label_group"] for r in val_rows]
        label_map = read_json(splits_dir / "label_map.json")
        num_classes = len(label_map)

        seed_all(SEED)
        bundle = build_model_bundle(spec, num_classes=num_classes, paths=paths, pretrained=True)
        model = bundle.model.to(device)
        n_train_p, n_total_p = param_counts(model)
        print(
            f"[{spec.dir_name}] Params: {n_total_p/1e6:.2f}M total | {n_train_p/1e6:.2f}M trainable ({n_train_p/max(1,n_total_p)*100:.1f}%)",
            flush=True,
        )

        train_img = load_cached_embedding(paths, "nfnet_f0", "train") if spec.key == "early_concat" else None
        train_txt = load_cached_embedding(paths, "e5_large", "train") if spec.key == "early_concat" else None
        val_img = load_cached_embedding(paths, "nfnet_f0", "val") if spec.key == "early_concat" else None
        val_txt = load_cached_embedding(paths, "e5_large", "val") if spec.key == "early_concat" else None

        train_ds = build_dataset(spec, train_rows, bundle, True, paths, label_map, train_img, train_txt)
        val_ds = build_dataset(spec, val_rows, bundle, False, paths, None, val_img, val_txt)

        optimizer = torch.optim.AdamW(
            model.optimizer_param_groups(spec.lr_backbone, spec.lr_head),
            weight_decay=spec.weight_decay,
        )

        # Compute exact total optimizer steps across all epochs
        sample_steps_per_epoch = len(build_epoch_step_batches(len(train_ds), spec.effective_batch, spec.micro_batch, 0))
        total_opt_steps = spec.epochs * sample_steps_per_epoch
        warmup_steps = spec.warmup_epochs * sample_steps_per_epoch
        scheduler = _cosine_warmup_scheduler(optimizer, total_opt_steps, warmup_steps)

        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        criterion = nn.CrossEntropyLoss()

        write_json(run_dir / "configuration.json", {**spec.fingerprint_dict(), "fingerprint": fp, "num_classes": num_classes})

        state: Dict[str, Any] = {
            "epoch": 0,
            "step_idx": 0,
            "best": None,
            "best_epoch": None,
            "history": [],
            "partial_loss": 0.0,
            "partial_correct": 0,
            "partial_total": 0,
        }
        last_pt = run_dir / "last.pt"
        if last_pt.exists():
            print(f"[{spec.dir_name}] Resuming from {last_pt} ...", flush=True)
            saved = torch.load(str(last_pt), map_location="cpu", weights_only=False)
            if saved.get("fingerprint") != fp:
                raise RuntimeError(
                    f"Checkpoint fingerprint mismatch in {last_pt}. Do not mix different splits/configs."
                )
            load_trainable_state_dict(model, saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            if saved.get("scaler") is not None and use_amp:
                scaler.load_state_dict(saved["scaler"])
            state = saved["state"]
            restore_rng(saved.get("rng", {}), device)
            del saved
            print(
                f"[{spec.dir_name}] Resumed at epoch {state['epoch'] + 1}/{spec.epochs}, step_idx={state['step_idx']}",
                flush=True,
            )

        staging_dir = paths.work_dir / "ckpt_stage" if paths.work_dir != paths.data_dir else None

        def save_last() -> None:
            torch_save(
                last_pt,
                {
                    "fingerprint": fp,
                    "model": trainable_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if use_amp else None,
                    "state": state,
                    "rng": rng_state(device),
                },
                staging_dir=staging_dir,
            )

        use_workers = spec.modality in ("image", "multimodal") and spec.key != "early_concat"
        num_workers = default_num_workers() if use_workers else 0
        last_save = time.monotonic()
        last_heartbeat = 0.0

        while state["epoch"] < spec.epochs:
            epoch = state["epoch"]
            t_epoch = time.monotonic()
            if state["step_idx"] == 0:
                seed_all(SEED + epoch)

            step_batches = build_epoch_step_batches(len(train_ds), spec.effective_batch, spec.micro_batch, epoch)
            total_steps_ep = len(step_batches)
            sampler = _MicroBatchSampler(step_batches, start_step=state["step_idx"])
            dl = DataLoader(
                train_ds,
                batch_sampler=sampler,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
                collate_fn=bundle.collate_fn,
            )
            it = iter(dl)

            model.train()
            for s_idx in range(state["step_idx"], total_steps_ep):
                micros = step_batches[s_idx]
                step_total = sum(len(m) for m in micros)
                optimizer.zero_grad(set_to_none=True)

                for micro in micros:
                    batch = move_batch_to_device(next(it), device)
                    labels = batch["label"]
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits, _ = model(batch, labels)
                        loss_raw = criterion(logits, labels)
                        loss_scaled = loss_raw * (float(labels.size(0)) / float(step_total))
                    scaler.scale(loss_scaled).backward()

                    state["partial_loss"] += float(loss_raw.detach().item()) * int(labels.size(0))
                    state["partial_correct"] += int((logits.detach().argmax(dim=1) == labels).sum().item())
                    state["partial_total"] += int(labels.size(0))

                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=spec.grad_clip,
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                state["step_idx"] = s_idx + 1

                now = time.monotonic()
                if now - last_heartbeat >= HEARTBEAT_SECONDS:
                    progress(
                        model_root,
                        stage="training",
                        model=spec.key,
                        epoch=epoch + 1,
                        max_epochs=spec.epochs,
                        step=state["step_idx"],
                        steps_per_epoch=total_steps_ep,
                        seconds_since_checkpoint=round(now - last_save, 1),
                    )
                    last_heartbeat = now

                if now - last_save >= SAVE_SECONDS:
                    save_last()
                    last_save = time.monotonic()
                    progress(
                        model_root,
                        stage="checkpoint_saved",
                        model=spec.key,
                        epoch=epoch + 1,
                        max_epochs=spec.epochs,
                        step=state["step_idx"],
                        steps_per_epoch=total_steps_ep,
                    )
                    print(
                        f"[{spec.dir_name}] 10-min checkpoint saved (epoch {epoch+1}/{spec.epochs}, step {state['step_idx']}/{total_steps_ep})",
                        flush=True,
                    )

            del it, dl

            # Epoch validation
            train_loss = state["partial_loss"] / max(1, state["partial_total"])
            train_acc = state["partial_correct"] / max(1, state["partial_total"])

            val_emb = _encode_validation(model, val_ds, bundle.collate_fn, spec.eval_batch, device, use_workers)
            sweep = evaluate_threshold_sweep(val_emb, val_emb, val_groups, THRESHOLDS, top_k=TOP_K_MATCHES)
            best_tau_row = select_best_threshold(sweep)
            ranking = evaluate_ranking(val_emb, val_emb, val_groups, ks=(1, 5, 10))

            lrs = [pg["lr"] for pg in optimizer.param_groups]
            row = {
                "epoch": epoch + 1,
                "lr_backbone": lrs[0] if len(lrs) > 1 else 0.0,
                "lr_head": lrs[-1],
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_mean_f1": round(best_tau_row["mean_f1"], 6),
                "val_precision": round(best_tau_row["mean_precision"], 6),
                "val_recall": round(best_tau_row["mean_recall"], 6),
                "val_best_tau": float(best_tau_row["threshold"]),
                "val_recall_at_1": round(ranking["recall@1"], 6),
                "val_recall_at_5": round(ranking["recall@5"], 6),
                "val_recall_at_10": round(ranking["recall@10"], 6),
                "val_map_at_10": round(ranking["map@10"], 6),
                "epoch_seconds": round(time.monotonic() - t_epoch, 2),
            }
            state["history"].append(row)

            if _improved(row, state["best"]):
                state["best"] = row
                state["best_epoch"] = epoch + 1
                torch_save(
                    run_dir / "best.pt",
                    {"fingerprint": fp, "epoch": epoch + 1, "model": trainable_state_dict(model)},
                    staging_dir=staging_dir,
                )
                _write_sweep_csv(sweep, run_dir / "val_threshold_sweep.csv")
                save_threshold_curve(
                    sweep,
                    row["val_best_tau"],
                    run_dir / "val_threshold_sweep.png",
                    title=f"{spec.display_name} — Best Val Sweep (ep {epoch + 1})",
                )

            state["epoch"] = epoch + 1
            state["step_idx"] = 0
            state["partial_loss"] = 0.0
            state["partial_correct"] = 0
            state["partial_total"] = 0

            _save_history_csv(state["history"], run_dir / "history.csv")
            save_learning_curves(state["history"], run_dir / "learning_curves.png", title=spec.display_name)
            save_last()
            last_save = time.monotonic()

            progress(
                model_root,
                stage="epoch_complete",
                model=spec.key,
                epoch=state["epoch"],
                max_epochs=spec.epochs,
                best_epoch=state["best_epoch"],
                best_val_mean_f1=state["best"]["val_mean_f1"],
            )
            print(
                f"[{spec.dir_name}] Epoch {state['epoch']:02d}/{spec.epochs} | "
                f"train_loss={row['train_loss']:.4f} acc={row['train_acc']*100:.1f}% | "
                f"val_f1={row['val_mean_f1']:.4f} (tau={row['val_best_tau']:.2f}) "
                f"R@1={row['val_recall_at_1']:.4f} mAP@10={row['val_map_at_10']:.4f} [{row['epoch_seconds']:.1f}s]",
                flush=True,
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if hasattr(train_ds, "close"):
            train_ds.close()
        if hasattr(val_ds, "close"):
            val_ds.close()

        result = {
            "model": spec.key,
            "dir_name": spec.dir_name,
            "display_name": spec.display_name,
            "seed": SEED,
            "fingerprint": fp,
            "status": "complete",
            "best_epoch": state["best_epoch"],
            "best_val_tau": state["best"]["val_best_tau"],
            "validation": state["best"],
            "checkpoint": "best.pt",
        }
        write_json(result_path, result)
        last_pt.unlink(missing_ok=True)
        del model, optimizer, scheduler, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        splits_to_cache = ("train", "val", "test_en", "test_vi") if spec.key in ("e5_large", "nfnet_f0") else ("val", "test_en", "test_vi")
        ensure_split_embeddings(spec.key, splits_to_cache, paths)
        progress(
            model_root,
            stage="validation_complete",
            model=spec.key,
            best_epoch=result["best_epoch"],
            best_val_mean_f1=result["validation"]["val_mean_f1"],
        )
        return result


def smoke_test_model(model_key: str, paths: RuntimePaths) -> None:
    """Quick 2-batch train + val smoke check isolated under result/smoke/<MODEL>/."""
    spec = get_spec(model_key)
    splits_dir = paths.splits_dir
    device = resolve_device(paths)
    smoke_root = paths.smoke_root(model_key)
    smoke_root.mkdir(parents=True, exist_ok=True)
    seed_all(SEED)

    train_rows = load_split_rows(splits_dir / "train.csv")[:16]
    val_rows = load_split_rows(splits_dir / "val.csv")[:16]
    val_groups = [r["label_group"] for r in val_rows]
    label_map = read_json(splits_dir / "label_map.json")

    if spec.key == "late_fusion":
        rng = np.random.default_rng(SEED)
        img_v = l2_normalize(rng.standard_normal((len(val_rows), 512)))
        txt_v = l2_normalize(rng.standard_normal((len(val_rows), 512)))
        fused = fuse_weighted_concat(img_v, txt_v, alpha=0.5)
        sweep = evaluate_threshold_sweep(fused, fused, val_groups, THRESHOLDS, top_k=TOP_K_MATCHES)
        assert len(sweep) == len(THRESHOLDS)
        print(f"SMOKE PASSED: {spec.dir_name} (device={device}) — synthetic late fusion verified.", flush=True)
        return

    bundle = build_model_bundle(spec, num_classes=len(label_map), paths=paths, pretrained=True)
    model = bundle.model.to(device)

    if spec.key == "early_concat":
        rng = np.random.default_rng(SEED)
        tr_i = l2_normalize(rng.standard_normal((len(train_rows), 512)))
        tr_t = l2_normalize(rng.standard_normal((len(train_rows), 512)))
        va_i = l2_normalize(rng.standard_normal((len(val_rows), 512)))
        va_t = l2_normalize(rng.standard_normal((len(val_rows), 512)))
    else:
        tr_i = tr_t = va_i = va_t = None

    train_ds = build_dataset(spec, train_rows, bundle, True, paths, label_map, tr_i, tr_t)
    val_ds = build_dataset(spec, val_rows, bundle, False, paths, None, va_i, va_t)

    if spec.trainable:
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        optimizer = torch.optim.AdamW(model.optimizer_param_groups(spec.lr_backbone, spec.lr_head), weight_decay=spec.weight_decay)
        criterion = nn.CrossEntropyLoss()
        dl = DataLoader(train_ds, batch_size=min(8, len(train_ds)), shuffle=False, num_workers=0, collate_fn=bundle.collate_fn)
        model.train()
        batch = move_batch_to_device(next(iter(dl)), device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits, _ = model(batch, batch["label"])
            loss = criterion(logits, batch["label"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

    val_emb = _encode_validation(model, val_ds, bundle.collate_fn, batch_size=8, device=device, use_workers=False)
    assert np.isfinite(val_emb).all()
    sweep = evaluate_threshold_sweep(val_emb, val_emb, val_groups, THRESHOLDS, top_k=TOP_K_MATCHES)
    assert len(sweep) == len(THRESHOLDS)
    if hasattr(train_ds, "close"):
        train_ds.close()
    if hasattr(val_ds, "close"):
        val_ds.close()
    write_json(smoke_root / "smoke.json", {"status": "passed", "model": spec.key, "device": str(device)})
    print(f"SMOKE PASSED: {spec.dir_name} (device={device}) (not a research result)", flush=True)
