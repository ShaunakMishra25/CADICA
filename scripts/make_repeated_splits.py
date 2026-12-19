"""Build extra patient-level stratified splits for repeated cross-validation.

The headline result rests on a single 5-fold partition of 42 patients, and two
training seeds agree *on that same partition*. That measures training-seed
variance, not split variance, which is the larger source of noise at this sample
size. This script generates alternative partitions, holding everything else fixed,
so the split is the only factor that changes.

Splits are written under ``data/folds/repeated/split_<seed>/`` and are
deterministic from ``data/manifests/sampled_frames.csv`` plus the seed, so they can
be regenerated at any time (and are git-ignored).

Usage::

    python scripts/make_repeated_splits.py --seeds 7 13 99 2024
"""

from __future__ import annotations

import argparse

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from cadica.config import FOLDS_DIR, N_SPLITS, SAMPLED_FRAMES_PATH
from cadica.data.loader import build_patient_index

SPLITS_DIR = FOLDS_DIR / "repeated"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        required=True,
        help="One fold-partition seed per repeated split.",
    )
    return parser.parse_args()


def build_split(seed: int) -> pd.DataFrame:
    """Return the frame manifest with a ``fold`` column for this split seed."""
    patients = build_patient_index()
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

    assignment = pd.Series(-1, index=patients.index, dtype=int)
    for fold, (_, val_index) in enumerate(
        splitter.split(patients["patient_id"], patients["severity"]), start=1
    ):
        assignment.loc[val_index] = fold

    if (assignment == -1).any():
        raise AssertionError(f"split {seed} left patients unassigned")

    fold_by_patient = dict(zip(patients["patient_id"], assignment, strict=True))

    sampled = pd.read_csv(SAMPLED_FRAMES_PATH)
    sampled = sampled.assign(fold=sampled["patient_id"].map(fold_by_patient))

    if sampled["fold"].isna().any():
        missing = sorted(set(sampled["patient_id"]) - set(fold_by_patient))
        raise AssertionError(f"frames reference unknown patients: {missing}")

    return sampled


def main() -> None:
    args = parse_args()

    for seed in args.seeds:
        sampled = build_split(seed)
        out_dir = SPLITS_DIR / f"split_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)

        for fold in range(1, N_SPLITS + 1):
            val_df = sampled[sampled["fold"] == fold].copy()
            train_df = sampled[sampled["fold"] != fold].copy()

            if val_df.empty:
                raise ValueError(f"split {seed} fold {fold} has no validation frames")

            train_patients = set(train_df["patient_id"])
            val_patients = set(val_df["patient_id"])
            if not train_patients.isdisjoint(val_patients):
                raise AssertionError(f"patient leakage in split {seed} fold {fold}")

            train_df.drop(columns=["fold"]).to_csv(
                out_dir / f"train_fold_{fold}.csv", index=False
            )
            val_df.drop(columns=["fold"]).to_csv(
                out_dir / f"val_fold_{fold}.csv", index=False
            )

        print(f"\nSplit seed {seed} -> {out_dir}")
        print(pd.crosstab(sampled.drop_duplicates("patient_id")["fold"],
                          sampled.drop_duplicates("patient_id")["severity"]).to_string())

    print(f"\nWrote {len(args.seeds)} split(s) under {SPLITS_DIR}")


if __name__ == "__main__":
    main()
