"""Operating-point analysis for obstructive-disease prediction.

Reports the ROC operating table for the `>70%` decision instead of picking a
threshold on the validation folds. Choosing a threshold on validation data would
leak selection into the reported number, so this script only *reports* sensitivity
at fixed specificity and specificity at fixed sensitivity.

Usage::

    python scripts/operating_points.py --run-tag e18_bin_cnn_s137
    python scripts/operating_points.py --run-tag e9_norm_wce_s42_vmax

Writes per-fold and pooled CSVs to ``results/`` (git-ignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cadica.config import N_SPLITS, RESULTS_DIR
from cadica.operating import fold_operating_point, pooled_operating_point


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True, help="Run tag to analyse.")
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=list(range(1, N_SPLITS + 1)),
    )
    parser.add_argument(
        "--variant",
        choices=("last", "best"),
        default="last",
        help="Which saved predictions to read.",
    )
    return parser.parse_args()


def prediction_path(run_tag: str, fold: int, variant: str) -> Path:
    if variant == "last":
        name = f"{run_tag}_patient_predictions_fold_{fold}.csv"
    else:
        name = f"{run_tag}_best_patient_predictions_fold_{fold}.csv"
    return RESULTS_DIR / name


def main() -> None:
    args = parse_args()

    rows = []
    tables = []
    for fold in args.folds:
        path = prediction_path(args.run_tag, fold, args.variant)
        if not path.exists():
            raise FileNotFoundError(f"Missing predictions {path}")
        table_fold = pd.read_csv(path)
        tables.append(table_fold)
        row = fold_operating_point(table_fold)
        row["fold"] = fold
        rows.append(row)

    table = pd.DataFrame(rows).set_index("fold")
    pooled = pooled_operating_point(tables)

    out_path = RESULTS_DIR / f"{args.run_tag}_{args.variant}_operating_points.csv"
    pooled_path = (
        RESULTS_DIR / f"{args.run_tag}_{args.variant}_operating_points_pooled.csv"
    )
    table.to_csv(out_path)
    pd.Series(pooled, name="value").to_csv(pooled_path, header=True)

    print("=" * 66)
    print("OPERATING-POINT ANALYSIS (report only, no validation tuning)")
    print("=" * 66)
    print(f"Run tag: {args.run_tag} | variant: {args.variant} | folds: {args.folds}")

    print("\nPer fold:")
    print(table.round(3).to_string())

    print("\nMean +/- std across folds:")
    for column in table.columns:
        values = table[column].astype(float)
        if values.notna().any():
            print(f"  {column:<28} {values.mean():.3f} +/- {values.std(ddof=1):.3f}")

    print("\nPooled out-of-fold (each patient scored by a model that never saw them):")
    for key, value in pooled.items():
        print(f"  {key:<28} {value:.3f}")

    print(
        "\nInterpretation: sensitivity_at_spec_* answers 'how many obstructive "
        "patients are found if we accept this false-positive rate'. No threshold was "
        "chosen on the validation folds, so these numbers are unbiased. Prefer the "
        "pooled rows for the curve: with ~3 negatives per fold, per-fold specificity "
        "can only take 0, 1/3, 2/3 or 1."
    )
    print(f"\nWrote {out_path}")
    print(f"Wrote {pooled_path}")


if __name__ == "__main__":
    main()
