"""Generate report figures from saved results (no training required)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import balanced_accuracy_score

from cadica.config import N_SPLITS, RESULTS_DIR

FIG_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"

REPEATED_TAGS = [
    ("split 42 (E15)", "e15_bin_cnn_s42"),
    ("split 7", "r7_bin_s42"),
    ("split 13", "r13_bin_s42"),
    ("split 99", "r99_bin_s42"),
    ("split 2024", "r2024_bin_s42"),
]

EQUALIZE_TAGS = [
    ("split 42", "e15_bin_cnn_s42", "e22_bin_eq_s42"),
    ("split 7", "r7_bin_s42", "r7_bin_eq_s42"),
    ("split 13", "r13_bin_s42", "r13_bin_eq_s42"),
    ("split 99", "r99_bin_s42", "r99_bin_eq_s42"),
    ("split 2024", "r2024_bin_s42", "r2024_bin_eq_s42"),
]

SAMPLER_TAGS = [
    ("s42 split 42", "e15_bin_cnn_s42", "e25_bin_sampler_s42"),
    ("s42 split 7", "r7_bin_s42", "r7_bin_sampler_s42"),
    ("s42 split 13", "r13_bin_s42", "r13_bin_sampler_s42"),
    ("s42 split 99", "r99_bin_s42", "r99_bin_sampler_s42"),
    ("s42 split 2024", "r2024_bin_s42", "r2024_bin_sampler_s42"),
    ("s137 split 42", "e18_bin_cnn_s137", "e30_bin_sampler_s137"),
    ("s137 split 7", "r7_bin_s137", "r7_bin_sampler_s137"),
    ("s137 split 13", "r13_bin_s137", "r13_bin_sampler_s137"),
    ("s137 split 99", "r99_bin_s137", "r99_bin_sampler_s137"),
    ("s137 split 2024", "r2024_bin_s137", "r2024_bin_sampler_s137"),
]

CONFIRMATORY_SAMPLER_TAGS = [
    ("314 / s2025", "r314_bin_s2025", "r314_bin_sampler_s2025"),
    ("314 / s2026", "r314_bin_s2026", "r314_bin_sampler_s2026"),
    ("159 / s2025", "r159_bin_s2025", "r159_bin_sampler_s2025"),
    ("159 / s2026", "r159_bin_s2026", "r159_bin_sampler_s2026"),
    ("2718 / s2025", "r2718_bin_s2025", "r2718_bin_sampler_s2025"),
    ("2718 / s2026", "r2718_bin_s2026", "r2718_bin_sampler_s2026"),
]


def load_predictions(run_tag: str) -> list[pd.DataFrame]:
    tables = []
    for fold in range(1, N_SPLITS + 1):
        path = RESULTS_DIR / f"{run_tag}_patient_predictions_fold_{fold}.csv"
        if not path.exists():
            return []
        tables.append(pd.read_csv(path))
    return tables


def plot_repeated_cv() -> None:
    rows = []
    for label, tag in REPEATED_TAGS:
        tables = load_predictions(tag)
        if not tables:
            continue
        for fold, table in enumerate(tables, start=1):
            y = table["actual"].astype(int).to_numpy()
            pred = table["predicted"].astype(int).to_numpy()
            rows.append(
                {
                    "partition": label,
                    "fold": fold,
                    "balanced_accuracy": balanced_accuracy_score(y, pred),
                }
            )
    if not rows:
        return
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    partitions = list(dict.fromkeys(frame["partition"]))
    for i, part in enumerate(partitions):
        values = frame.loc[frame["partition"] == part, "balanced_accuracy"]
        ax.scatter(
            np.full(len(values), i) + np.linspace(-0.08, 0.08, len(values)),
            values,
            color="#2b6cb0",
            s=45,
            zorder=3,
        )
        ax.hlines(
            values.mean(),
            i - 0.25,
            i + 0.25,
            color="#c53030",
            linewidth=2,
            label="partition mean" if i == 0 else None,
        )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="chance")
    ax.set_xticks(range(len(partitions)))
    ax.set_xticklabels(partitions)
    ax.set_ylabel("Fold-level balanced accuracy")
    ax.set_title("Repeated patient-level CV: binary scratch CNN (seed 42)")
    ax.set_ylim(0.25, 1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "repeated_cv_balanced_accuracy.png", dpi=180)
    plt.close(fig)


def plot_equalize_repeated_cv() -> None:
    def partition_metrics(tag: str) -> tuple[float, float] | None:
        tables = load_predictions(tag)
        if not tables:
            return None
        frames = []
        for fold, table in enumerate(tables, start=1):
            table = table.copy()
            table["fold"] = fold
            frames.append(table)
        combined = pd.concat(frames, ignore_index=True)
        y = combined["actual"].astype(int).to_numpy()
        pred = combined["predicted"].astype(int).to_numpy()
        ranks = combined.groupby("fold")["p_>70%"].rank(pct=True).to_numpy()
        return (
            float(balanced_accuracy_score(y, pred)),
            float(roc_auc_score(y, ranks)),
        )

    rows = []
    for label, base_tag, eq_tag in EQUALIZE_TAGS:
        base = partition_metrics(base_tag)
        eq = partition_metrics(eq_tag)
        if base is None or eq is None:
            return
        rows.append((label, base, eq))
    if not rows:
        return

    positions = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, index, title in (
        (axes[0], 0, "Balanced accuracy (OOF)"),
        (axes[1], 1, "Rank-pooled AUC (OOF)"),
    ):
        base_values = [row[1][index] for row in rows]
        eq_values = [row[2][index] for row in rows]
        for pos, base_value, eq_value in zip(
            positions, base_values, eq_values, strict=True
        ):
            ax.plot([pos, pos], [base_value, eq_value], color="gray", alpha=0.5)
        ax.scatter(
            positions, base_values, color="#2b6cb0", label="z-score (adopted)", zorder=3
        )
        ax.scatter(
            positions,
            eq_values,
            color="#dd6b20",
            label="equalize + z-score",
            zorder=3,
        )
        ax.set_xticks(positions)
        ax.set_xticklabels([row[0] for row in rows], rotation=25, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Histogram equalization probe across patient-level partitions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "equalize_repeated_cv.png", dpi=180)
    plt.close(fig)


def plot_sampler_repeated_cv() -> None:
    def partition_metrics(tag: str) -> tuple[float, float] | None:
        tables = load_predictions(tag)
        if not tables:
            return None
        frames = []
        for fold, table in enumerate(tables, start=1):
            table = table.copy()
            table["fold"] = fold
            frames.append(table)
        combined = pd.concat(frames, ignore_index=True)
        y = combined["actual"].astype(int).to_numpy()
        pred = combined["predicted"].astype(int).to_numpy()
        ranks = combined.groupby("fold")["p_>70%"].rank(pct=True).to_numpy()
        return (
            float(balanced_accuracy_score(y, pred)),
            float(roc_auc_score(y, ranks)),
        )

    rows = []
    for label, base_tag, sampler_tag in SAMPLER_TAGS:
        base = partition_metrics(base_tag)
        sampler = partition_metrics(sampler_tag)
        if base is None or sampler is None:
            continue
        rows.append((label, base, sampler))
    if not rows:
        return

    positions = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, index, title in (
        (axes[0], 0, "Balanced accuracy (OOF)"),
        (axes[1], 1, "Rank-pooled AUC (OOF)"),
    ):
        base_values = [row[1][index] for row in rows]
        sampler_values = [row[2][index] for row in rows]
        for pos, base_value, sampler_value in zip(
            positions, base_values, sampler_values, strict=True
        ):
            ax.plot(
                [pos, pos],
                [base_value, sampler_value],
                color="gray",
                alpha=0.5,
            )
        ax.scatter(
            positions,
            base_values,
            color="#2b6cb0",
            label="weighted CE (adopted)",
            zorder=3,
        )
        ax.scatter(
            positions,
            sampler_values,
            color="#dd6b20",
            label="CE + balanced sampler",
            zorder=3,
        )
        ax.axvline(4.5, color="gray", linestyle=":", linewidth=1)
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [row[0] for row in rows], rotation=35, ha="right", fontsize=8
        )
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Binary sampler-only probe across patient-level partitions and seeds"
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG_DIR / "sampler_repeated_cv.png", dpi=180)
    plt.close(fig)


def plot_confirmatory_sampler_cv() -> None:
    def pair_metrics(tag: str) -> tuple[float, float] | None:
        tables = load_predictions(tag)
        if not tables:
            return None
        combined = pd.concat(tables, ignore_index=True)
        y = combined["actual"].astype(int).to_numpy()
        pred = combined["predicted"].astype(int).to_numpy()
        positive = y == 1
        return (
            float(balanced_accuracy_score(y, pred)),
            float((pred[positive] == 1).mean()),
        )

    rows = []
    for label, base_tag, sampler_tag in CONFIRMATORY_SAMPLER_TAGS:
        base = pair_metrics(base_tag)
        sampler = pair_metrics(sampler_tag)
        if base is None or sampler is None:
            continue
        rows.append((label, base, sampler))
    if not rows:
        return

    positions = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, index, title in (
        (axes[0], 0, "Balanced accuracy (OOF)"),
        (axes[1], 1, "Recall `>70%` (OOF)"),
    ):
        base_values = [row[1][index] for row in rows]
        sampler_values = [row[2][index] for row in rows]
        for pos, base_value, sampler_value in zip(
            positions, base_values, sampler_values, strict=True
        ):
            ax.plot(
                [pos, pos],
                [base_value, sampler_value],
                color="gray",
                alpha=0.5,
            )
        ax.scatter(
            positions,
            base_values,
            color="#2b6cb0",
            label="weighted CE (adopted)",
            zorder=3,
        )
        ax.scatter(
            positions,
            sampler_values,
            color="#dd6b20",
            label="CE + balanced sampler (rejected)",
            zorder=3,
        )
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [row[0] for row in rows], rotation=35, ha="right", fontsize=8
        )
        ax.set_ylim(0.45, 0.95)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Pre-registered confirmatory sampler test (fresh partitions and seeds)"
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(FIG_DIR / "confirmatory_sampler_cv.png", dpi=180)
    plt.close(fig)


def plot_binary_confusion() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, (title, tag) in zip(
        axes,
        [("E15 seed 42", "e15_bin_cnn_s42"), ("E18 seed 137", "e18_bin_cnn_s137")],
        strict=True,
    ):
        tables = load_predictions(tag)
        if not tables:
            ax.axis("off")
            continue
        combined = pd.concat(tables, ignore_index=True)
        matrix = confusion_matrix(
            combined["actual"].astype(int), combined["predicted"].astype(int), labels=[0, 1]
        )
        ax.imshow(matrix, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                    fontsize=14,
                )
        ax.set_xticks([0, 1], ["<=70%", ">70%"])
        ax.set_yticks([0, 1], ["<=70%", ">70%"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{title} (42 patients)")
    fig.suptitle("Aggregated patient-level confusion matrices")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "binary_confusion.png", dpi=180)
    plt.close(fig)


def plot_roc() -> None:
    grid = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for tag, label in [
        ("e15_bin_cnn_s42", "E15 seed 42"),
        ("e18_bin_cnn_s137", "E18 seed 137"),
    ]:
        tables = load_predictions(tag)
        if not tables:
            continue
        curves = []
        for table in tables:
            y = (table["actual"].astype(int) == 1).to_numpy()
            p = table["p_>70%"].astype(float).to_numpy()
            fpr, tpr, _ = roc_curve(y, p)
            curves.append(np.interp(grid, fpr, tpr))
        mean_tpr = np.mean(curves, axis=0)
        std_tpr = np.std(curves, axis=0)
        ax.plot(grid, mean_tpr, label=label)
        ax.fill_between(
            grid,
            np.clip(mean_tpr - std_tpr, 0, 1),
            np.clip(mean_tpr + std_tpr, 0, 1),
            alpha=0.15,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("Obstructive disease ROC, mean ± std across 5 folds")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "binary_roc.png", dpi=180)
    plt.close(fig)


def plot_brightness() -> None:
    path = RESULTS_DIR / "brightness_analysis.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    features = data["per_frame_stats"]
    names = [
        "raw_mean",
        "raw_std",
        "raw_grad_energy",
        "std_grad_energy",
        "std_skew",
        "std_entropy",
    ]
    labels = [
        "Raw mean intensity",
        "Raw intensity std",
        "Raw gradient energy",
        "Std. gradient energy",
        "Std. skewness",
        "Std. entropy",
    ]
    aucs = [features[name]["auc_obstructive"] for name in names]
    # orient every feature so >0.5 means more likely obstructive
    oriented = [max(a, 1 - a) for a in aucs]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.barh(labels, oriented, color="#2b6cb0")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    for bar, auc in zip(bars, aucs, strict=True):
        ax.text(
            bar.get_width() + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"AUC={auc:.2f}",
            va="center",
            fontsize=9,
        )
    if data.get("model_scores"):
        model = data["model_scores"]["e15_bin_cnn_s42"]
        ax.axvline(
            model["auc_unweighted_rank"],
            color="#c53030",
            linestyle="-",
            linewidth=2,
            label=f"E15 model rank AUC {model['auc_unweighted_rank']:.2f}",
        )
        ax.axvline(
            model["auc_overlap_subset"],
            color="#c53030",
            linestyle=":",
            linewidth=2,
            label=f"E15 overlap subset AUC {model['auc_overlap_subset']:.2f}",
        )
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Patient-level AUC for >70% (orientation-free)")
    ax.set_title("Image statistics vs label: brightness confound check")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "brightness_auc.png", dpi=180)
    plt.close(fig)


def plot_preprocessing_probe() -> None:
    path = RESULTS_DIR / "preprocessing_probe.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    features = data["features"]
    keys = [
        "std_grad_energy",
        "std_laplacian_energy",
        "std_skew",
        "std_entropy",
        "raw_mean",
    ]
    labels = [
        "Std. gradient energy",
        "Std. Laplacian energy",
        "Std. skewness",
        "Std. entropy",
        "Raw mean intensity",
    ]
    base = [features[key]["base_auc"] for key in keys]
    equalized = [features[key]["eq_auc"] for key in keys]
    positions = np.arange(len(keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(
        positions - width / 2,
        base,
        width,
        label="z-score (adopted)",
        color="#2b6cb0",
    )
    ax.bar(
        positions + width / 2,
        equalized,
        width,
        label="histogram equalize + z-score",
        color="#dd6b20",
    )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Patient-level AUC for >70%")
    ax.set_title("Does histogram equalization remove class-correlated image statistics?")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "preprocessing_probe.png", dpi=180)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_repeated_cv()
    plot_binary_confusion()
    plot_roc()
    plot_brightness()
    plot_preprocessing_probe()
    plot_equalize_repeated_cv()
    plot_sampler_repeated_cv()
    plot_confirmatory_sampler_cv()
    print(f"Wrote figures to {FIG_DIR}")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
