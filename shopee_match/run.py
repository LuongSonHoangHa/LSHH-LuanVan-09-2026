"""Command-line entrypoint for data preparation, smoke checks, training, embedding, and evaluation."""

from __future__ import annotations

import argparse
from typing import Optional

from shopee_match.config import MODEL_ORDER, get_paths


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Shopee/VN Multimodal Product Matching Runner")
    parser.add_argument(
        "command",
        choices=["prepare", "smoke", "train", "embed", "evaluate", "evaluate-all"],
        help="Execution stage",
    )
    parser.add_argument(
        "--model",
        default="e5_large",
        help=f"Model key ({', '.join(MODEL_ORDER)})",
    )
    parser.add_argument("--force", action="store_true", help="Force re-prepare or re-extract embeddings")
    parser.add_argument("--skip-zip", action="store_true", help="Skip packing images.zip during prepare")
    args = parser.parse_args(argv)

    paths = get_paths()

    if args.command == "prepare":
        from shopee_match.data.prepare import prepare_dataset

        prepare_dataset(paths, force=args.force, skip_zip=args.skip_zip)
        return

    if args.command == "smoke":
        from shopee_match.engine.trainer import smoke_test_model

        smoke_test_model(args.model, paths)
        return

    if args.command == "train":
        from shopee_match.engine.trainer import train_model

        train_model(args.model, paths)
        return

    if args.command == "embed":
        from shopee_match.engine.embed import ensure_split_embeddings

        splits = ("train", "val", "test_en", "test_vi") if args.model in ("e5_large", "nfnet_f0") else ("val", "test_en", "test_vi")
        ensure_split_embeddings(args.model, splits, paths, force=args.force)
        return

    if args.command == "evaluate":
        from shopee_match.engine.evaluate import evaluate_model

        evaluate_model(args.model, paths)
        return

    if args.command == "evaluate-all":
        from shopee_match.engine.evaluate import evaluate_all_models

        evaluate_all_models(paths)
        return


if __name__ == "__main__":
    main()

