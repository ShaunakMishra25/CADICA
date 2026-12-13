"""Re-score saved checkpoints under a chosen patient-level pooling strategy.

Training writes patient predictions using one pooling rule. This CLI reloads the
stored checkpoints and rewrites those predictions, so a protocol change such as
``--eval-aggregation`` can be applied without retraining.

Predictions are written under ``--output-tag`` (default ``<run-tag>_<mode>``) so
historical files are never overwritten. Feed that tag to ``cadica-aggregate``.
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from cadica.cli.aggregate import fold_metrics
from cadica.cli.train import evaluate_patient_level, set_seed, write_predictions
from cadica.config import (
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    N_SPLITS,
    RESULTS_DIR,
    val_fold_path,
)
from cadica.data import CADICADataset, build_eval_transform
from cadica.evaluation import AGGREGATION_MODES
from cadica.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--run-tag",
        default="baseline",
        help="Run tag whose checkpoints should be re-scored.",
    )

    parser.add_argument(
        "--variant",
        choices=("last", "best"),
        default="last",
        help="Which checkpoint to score.",
    )

    parser.add_argument(
        "--aggregation",
        choices=AGGREGATION_MODES,
        default="video_max",
        help="Patient-level pooling of frame probabilities.",
    )

    parser.add_argument(
        "--output-tag",
        default=None,
        help="Tag for the rewritten predictions. Defaults to <run-tag>_<short mode>.",
    )

    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=list(range(1, N_SPLITS + 1)),
    )

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None)

    return parser.parse_args()


_TAG_SUFFIX = {"patient_mean": "pmean", "video_mean": "vmean", "video_max": "vmax"}


def main() -> None:
    args = parse_args()
    set_seed(0)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    output_tag = args.output_tag or f"{args.run_tag}_{_TAG_SUFFIX[args.aggregation]}"

    print(f"Run tag: {args.run_tag}")
    print(f"Variant: {args.variant}")
    print(f"Aggregation: {args.aggregation}")
    print(f"Output tag: {output_tag}")

    summary_rows = []

    for fold in args.folds:
        checkpoint_path = CHECKPOINTS_DIR / (
            f"{args.run_tag}_fold_{fold}_{args.variant}.pt"
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint.get("config", {})

        model = build_model(
            backbone=config.get("backbone", "cnn"),
            num_classes=len(config.get("class_names", CLASS_NAMES)),
            pretrained=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        dataset = CADICADataset(
            csv_path=val_fold_path(fold),
            transform=build_eval_transform(
                intensity_norm=config.get("intensity_norm", "none")
            ),
            task=config.get("task", "3class"),
        )

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

        results = evaluate_patient_level(
            model, loader, device, aggregation=args.aggregation
        )

        prediction_path = RESULTS_DIR / (
            f"{output_tag}_patient_predictions_fold_{fold}.csv"
        )
        write_predictions(prediction_path, results)

        metrics = fold_metrics(pd.read_csv(prediction_path))
        metrics["fold"] = fold
        summary_rows.append(metrics)

        print(
            f"fold {fold}: macro F1 {metrics['macro_f1']:.4f} | "
            f"bal acc {metrics['balanced_accuracy']:.4f} | "
            f"QWK {metrics['qwk']:.4f} | MAE {metrics['ordinal_mae']:.4f}"
        )

    summary = pd.DataFrame(summary_rows).set_index("fold")
    summary_path = RESULTS_DIR / f"{output_tag}_per_fold.csv"
    summary.to_csv(summary_path)

    print("\nMean +/- std across folds:")
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "qwk", "ordinal_mae"):
        print(
            f"  {metric:<18} {summary[metric].mean():.4f} "
            f"+/- {summary[metric].std():.4f}"
        )

    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
