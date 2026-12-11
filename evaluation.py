"""Shared scoring and plotting helpers for the decision tree, logistic regression, and MLP notebooks.

Single-label helpers (score, choose_cutoff, plot_*) work on one 0/1 label such as
walking. Multilabel helpers (label_scores, choose_label_cutoffs, macro_scores,
plot_label_*) work on label matrices where NaN means "unknown": unknown entries
are never scored.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

CUTOFFS = np.round(np.arange(0.1, 1.0, 0.1), 1)
TARGET_POINTS = 5  # project goal: within five percentage points of all phone features


def score(y_true, y_pred):
    """Walking recall, precision, F1, and balanced accuracy for 0/1 predictions."""
    return {
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def cutoff_table(probabilities, y_true, cutoffs=CUTOFFS):
    """Score every cutoff: predict walking when probability > cutoff."""
    return pd.DataFrame(
        [score(y_true, (probabilities > cutoff).astype(int)) for cutoff in cutoffs],
        index=pd.Index(cutoffs, name="Cutoff"),
    )


def choose_cutoff(probabilities, y_true, metric="Balanced accuracy", cutoffs=CUTOFFS):
    """Return (best cutoff by metric, full cutoff table); ties keep the lowest cutoff."""
    table = cutoff_table(probabilities, y_true, cutoffs)
    return float(table[metric].idxmax()), table


def plot_walking_confusion_matrix(conf, title):
    row_totals = conf.sum(axis=1, keepdims=True)
    rates = np.divide(
        conf, row_totals, out=np.zeros_like(conf, dtype=float), where=row_totals != 0
    )
    disp = ConfusionMatrixDisplay(rates, display_labels=["Not walking", "Walking"])
    disp.plot(values_format=".1%", im_kw={"vmin": 0, "vmax": 1})
    for (row, col), count in np.ndenumerate(conf):
        disp.text_[row, col].set_text(f"{count:,}\n({rates[row, col]:.1%})")

    colorbar = disp.im_.colorbar
    colorbar.set_label("Share of true-label row")
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    disp.ax_.set_title(title)
    disp.figure_.tight_layout()
    return disp


def plot_predictions_confusion_matrix(y_true, y_pred, title):
    conf = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return plot_walking_confusion_matrix(conf, title)


def plot_cutoff_curves(table, chosen_cutoff, title):
    """Recall, precision, F1, and balanced accuracy across cutoffs."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for column, style in zip(table.columns, ["o-", "s-", "^-", "D-"]):
        ax.plot(table.index, table[column], style, label=column)
    ax.axvline(chosen_cutoff, color="gray", linestyle="--", label=f"Chosen cutoff {chosen_cutoff:.1f}")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Cutoff (predict walking when probability > cutoff)")
    ax.set_ylabel("Validation score")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize="small")
    fig.tight_layout()
    return ax


def plot_probability_histogram(probabilities, y_true, cutoff, title):
    """Where each class's predicted walking probabilities fall."""
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 41)
    for label, name in ((0, "Not walking"), (1, "Walking")):
        values = probabilities[y_true == label]
        ax.hist(values, bins=bins, weights=np.full(len(values), 1 / max(len(values), 1)),
                alpha=0.6, label=f"{name} ({len(values):,} rows)")
    ax.axvline(cutoff, color="black", linestyle="--", label=f"Cutoff {cutoff:.1f}")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Predicted walking probability")
    ax.set_ylabel("Share of rows in that class")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return ax


def plot_roc_pr(y_true, probabilities_by_model, title):
    """ROC and precision-recall curves for one or more models on the same rows."""
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, probabilities in probabilities_by_model.items():
        RocCurveDisplay.from_predictions(y_true, probabilities, name=name, ax=roc_ax)
        PrecisionRecallDisplay.from_predictions(y_true, probabilities, name=name, ax=pr_ax)
    roc_ax.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Chance")
    roc_ax.set_title("ROC curve")
    roc_ax.legend(loc="lower right", fontsize="small")
    walking_share = np.mean(y_true)
    pr_ax.axhline(walking_share, color="gray", linestyle=":", label=f"Chance ({walking_share:.1%})")
    pr_ax.set_title("Precision-recall curve")
    pr_ax.legend(loc="upper right", fontsize="small")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_sensor_groups(comparison, column, title, baseline_group="All phone features"):
    """Horizontal bars per sensor group, with the five-point target marked."""
    values = comparison[column]
    baseline = values[baseline_group]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(values) + 2))
    colors = ["tab:gray" if name == baseline_group else "tab:blue" for name in values.index]
    bars = ax.barh(values.index, values, color=colors)
    ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=3)
    ax.axvline(baseline - TARGET_POINTS / 100, color="tab:red", linestyle="--",
               label=f"Target: within {TARGET_POINTS} points of all features")
    ax.set_xlim(max(0, values.min() - 0.15), min(1, values.max() + 0.08))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.invert_yaxis()
    ax.set_xlabel(column)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize="small")
    fig.tight_layout()
    return ax


# ---------------------------------------------------------------------------------
# Multilabel helpers: Y is (rows, labels) with 1, 0, or NaN (unknown); P holds
# predicted probabilities (NaN where a label has no model).

MIN_CUTOFF_EXAMPLES = 20  # validation positives and negatives needed to tune a label's cutoff

# Labels named in the project plan, shown in the confusion-matrix grids.
KEY_LABELS = [
    "FIX_walking", "SITTING", "LYING_DOWN", "SLEEPING",
    "BICYCLING", "TALKING", "COMPUTER_WORK", "LOC_home",
]


def _label_metrics(Y, P, cutoffs):
    """Recall, precision, F1, balanced accuracy per label at the given per-label cutoffs."""
    known = ~np.isnan(Y) & ~np.isnan(P)
    positive = known & (Y == 1)
    negative = known & (Y == 0)
    predicted = np.nan_to_num(P, nan=-1.0) > np.asarray(cutoffs)
    tp = (positive & predicted).sum(axis=0)
    fp = (negative & predicted).sum(axis=0)
    n_pos, n_neg = positive.sum(axis=0), negative.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(n_pos > 0, tp / n_pos, np.nan)
        specificity = np.where(n_neg > 0, (n_neg - fp) / n_neg, np.nan)
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        f1 = np.where(n_pos > 0, 2 * tp / (tp + fp + n_pos), np.nan)
    scorable = (n_pos > 0) & (n_neg > 0) & ~np.all(np.isnan(P), axis=0)
    metrics = {
        "Recall": recall,
        "Precision": precision,
        "F1": f1,
        "Balanced accuracy": (recall + specificity) / 2,
    }
    return {name: np.where(scorable, values, np.nan) for name, values in metrics.items()}, n_pos, n_neg


def choose_label_cutoffs(Y, P, cutoffs=CUTOFFS, min_examples=MIN_CUTOFF_EXAMPLES):
    """Per-label cutoff with the best balanced accuracy on (Y, P).

    Labels with fewer than min_examples positives or negatives keep 0.5. Ties keep
    the cutoff closest to 0.5.
    """
    n_labels = Y.shape[1]
    best_cutoffs = np.full(n_labels, 0.5)
    best = np.full(n_labels, -np.inf)
    for cutoff in sorted(cutoffs, key=lambda value: (abs(value - 0.5), value)):
        metrics, n_pos, n_neg = _label_metrics(Y, P, np.full(n_labels, cutoff))
        values = np.nan_to_num(metrics["Balanced accuracy"], nan=-np.inf)
        better = (n_pos >= min_examples) & (n_neg >= min_examples) & (values > best + 1e-12)
        best_cutoffs[better] = cutoff
        best[better] = values[better]
    return best_cutoffs


def label_scores(Y, P, cutoffs, labels):
    """One row per label: known rows, positives, cutoff, and scores (NaN if not scorable)."""
    metrics, n_pos, n_neg = _label_metrics(Y, P, cutoffs)
    table = pd.DataFrame({"Known": n_pos + n_neg, "Positives": n_pos, "Cutoff": cutoffs, **metrics},
                         index=pd.Index(labels, name="Label"))
    return table


def macro_scores(table):
    """Mean of each score across scorable labels (every label counts equally)."""
    scored = table.dropna(subset=["Balanced accuracy"])
    return {**scored[["Recall", "Precision", "F1", "Balanced accuracy"]].mean().to_dict(),
            "Labels scored": len(scored)}


def plot_label_scores(table, title, highlight=KEY_LABELS):
    """Balanced accuracy per label (sorted), with the macro mean and chance marked."""
    scored = table.dropna(subset=["Balanced accuracy"]).sort_values("Balanced accuracy")
    mean = scored["Balanced accuracy"].mean()
    colors = ["tab:orange" if name in highlight else "tab:blue" for name in scored.index]
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(scored) + 1.5))
    ax.barh(scored.index, scored["Balanced accuracy"], color=colors)
    ax.axvline(0.5, color="gray", linestyle=":", label="Chance (50%)")
    ax.axvline(mean, color="tab:red", linestyle="--", label=f"Mean across labels ({mean:.1%})")
    ax.set_xlim(0.3, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Balanced accuracy")
    ax.set_title(title + "\n(orange: labels named in the project plan)")
    ax.legend(loc="lower right", fontsize="small")
    fig.tight_layout()
    return ax


def plot_label_confusion_grid(Y, P, cutoffs, labels, title, show=KEY_LABELS):
    """Row-normalized confusion matrices for a few labels, side by side."""
    show = [label for label in show if label in labels]
    columns = 4
    rows = int(np.ceil(len(show) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.8 * rows))
    for ax, label in zip(np.ravel(axes), show):
        j = labels.index(label)
        known = ~np.isnan(Y[:, j]) & ~np.isnan(P[:, j])
        y_true = Y[known, j].astype(int)
        y_pred = (P[known, j] > cutoffs[j]).astype(int)
        conf = confusion_matrix(y_true, y_pred, labels=[0, 1])
        totals = conf.sum(axis=1, keepdims=True)
        rates = np.divide(conf, totals, out=np.zeros_like(conf, dtype=float), where=totals != 0)
        ax.imshow(rates, cmap="viridis", vmin=0, vmax=1)
        for (r, c), count in np.ndenumerate(conf):
            ax.text(c, r, f"{count:,}\n({rates[r, c]:.0%})", ha="center", va="center",
                    color="black" if rates[r, c] > 0.5 else "white", fontsize=9)
        ax.set_xticks([0, 1], ["No", "Yes"])
        ax.set_yticks([0, 1], ["No", "Yes"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        balanced = (rates[0, 0] + rates[1, 1]) / 2
        ax.set_title(f"{label}\ncutoff {cutoffs[j]:.1f}, balanced acc. {balanced:.0%}", fontsize=10)
    for ax in np.ravel(axes)[len(show):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_sensor_set_heatmap(tables, title, baseline="All phone features"):
    """Per-label change in balanced accuracy for each sensor set vs the baseline set.

    tables maps sensor-set name -> label_scores table on the same rows.
    """
    base = tables[baseline]["Balanced accuracy"].dropna().sort_values(ascending=False)
    reduced = [name for name in tables if name != baseline]
    difference = pd.DataFrame(
        {name: (tables[name]["Balanced accuracy"] - tables[baseline]["Balanced accuracy"]) * 100
         for name in reduced}
    ).loc[base.index]
    fig, ax = plt.subplots(figsize=(1.6 * len(reduced) + 4, 0.25 * len(difference) + 2))
    limit = max(1.0, float(np.nanmax(np.abs(difference.to_numpy()))))
    image = ax.imshow(difference, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(reduced)), reduced, rotation=30, ha="right")
    ax.set_yticks(range(len(difference)),
                  [f"{name} ({base[name]:.0%})" for name in difference.index], fontsize=8)
    for (r, c), value in np.ndenumerate(difference.to_numpy()):
        if np.isfinite(value):
            ax.text(c, r, f"{value:+.0f}", ha="center", va="center", fontsize=6)
    fig.colorbar(image, ax=ax, label="Change in balanced accuracy (points)", shrink=0.5)
    ax.set_title(title + f"\nrows: label ({baseline.lower()} score); red = worse with fewer sensors")
    fig.tight_layout()
    return ax


# ---------------------------------------------------------------------------------
# Saving figures: every notebook calls set_figure_dir once, then save_and_show()
# instead of plt.show(), so each plot is also written to results/<model>/figures/.

_figure_state = {"dir": None, "count": 0}


def set_figure_dir(path):
    """Save figures shown with save_and_show() to this folder (created if needed)."""
    from pathlib import Path

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.png"):
        old.unlink()  # a rerun replaces the previous figures
    _figure_state.update(dir=directory, count=0)
    return directory


def save_and_show(name=None):
    """Save the current figure as NN_<name>.png (name defaults to its title), then show it."""
    import re

    fig = plt.gcf()
    if _figure_state["dir"] is not None:
        if name is None:
            title = fig._suptitle.get_text() if fig._suptitle is not None else ""
            title = title or next((ax.get_title() for ax in fig.axes if ax.get_title()), "figure")
            name = title.split("\n")[0]
        _figure_state["count"] += 1
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:70]
        fig.savefig(_figure_state["dir"] / f"{_figure_state['count']:02d}_{slug}.png", dpi=120, bbox_inches="tight")
    plt.show()
