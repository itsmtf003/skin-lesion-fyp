"""Figures for the thesis and paper, made only from real run outputs.

Every figure reads from files that a real run wrote: history.csv and
test_metrics.json from `train` / `evaluate`, per_image_iou.csv and
summary.json from `explain`, profile_<model>.json from `profile`, and
the demo summary from `explain-demo`. If a file is missing, that
figure is skipped and the report says which file is missing. No
number is ever filled in, guessed, or made up.

What each figure shows, and where its numbers come from:
- training_curves: train and validation loss per epoch from
  history.csv, plus validation macro F1 per epoch from the same file.
  history.csv records no accuracy, so no accuracy curve is drawn.
  The caption on the figure says this plainly.
- confusion_matrix: counts from test_metrics.json, written by
  `evaluate`. Rows are true classes, columns are predicted classes.
- roc_pr_curves: one-vs-rest ROC and precision-recall curves per
  class, from per-image scores in test_predictions.json. Curves and
  AUC are computed here with numpy only, so no scikit-learn is needed.
- per_class_metrics: precision, recall, and F1 per class, from
  test_metrics.json, with support counts.
- iou_comparison: mean IoU at threshold 0.5 for Grad-CAM, Grad-CAM++,
  and EigenCAM, next to the centred-disc baseline, from the explain
  summary.json files. With more than one explain folder (one per
  seed), the bar shows the mean across seeds and the error bar shows
  the standard deviation.
- profiling: parameters in Millions, GFLOPs, and latency in ms per
  image, from profile_<model>.json files. GFLOPs is shown as "not
  measured" when the profile says so; it is never guessed.
- xai_overlay_grid: one row per sample lesion, with the original
  image, the ground-truth mask, and the three heatmap overlays side
  by side. The heatmap panels reuse the overlay code from
  explainability/visualize.py (its _heatmap_overlay blend), so no
  overlay logic is copied here. For a real run, the heatmaps are
  computed for a few sample images with the same explain functions
  the `explain` command uses, so the grid needs the checkpoint and
  the manifest. For the teacher demo, the saved demo heatmaps are
  used instead, and the figure is labelled as a demo.

Style: every figure is saved as a 300 DPI PNG and as a PDF, with
the same fonts and sizes. Lines use different line styles and
markers, bars use different grey shades and hatch patterns, so the
figures stay readable in black and white. Heatmap panels use the
standard jet colours from the overlay code, because red means high
attention there; the mask panel next to them is black and white.

Demo mode: pass demo=True (or the CLI --demo flag) when the inputs
are the synthetic teacher demo. Figure titles then carry a DEMO
note, file names start with "demo_", and a README is written in
the output folder saying the figures are synthetic and are not
real results.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

CLASSES = ["melanoma", "nevus", "basal_cell_carcinoma", "benign_keratosis"]
CLASS_LABELS = ["Melanoma", "Nevus", "Basal cell carcinoma", "Benign keratosis"]
XAI_METHODS = ("gradcam", "gradcam_plus", "eigencam")
XAI_LABELS = {
    "gradcam": "Grad-CAM",
    "gradcam_plus": "Grad-CAM++",
    "eigencam": "EigenCAM",
}
MODEL_LABELS = {
    "efficientnet_b0": "EfficientNet-B0",
    "vit_small": "ViT-Small",
    "hybrid_efficientnet_vit": "Hybrid EffNet-ViT",
    # Short key used by the teacher demo summary.
    "hybrid": "Hybrid EffNet-ViT",
}
DEMO_NOTE = "DEMO: synthetic data, not a real result"

# Grey shades and hatch patterns, one per series, so bars stay
# readable in black and white. White bars get a dark edge.
GREYS = ["#ffffff", "#bfbfbf", "#7f7f7f", "#404040"]
HATCHES = ["///", "\\\\\\", "...", "xxx"]
LINE_STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]


def _trapz(y, x):
    """Trapezoid integral. Works on numpy 1 (trapz) and numpy 2 (trapezoid)."""
    func = getattr(np, "trapezoid", None) or np.trapz
    return float(func(y, x))


def _apply_style():
    """One shared style for every figure: same fonts and sizes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 1.6,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "figure.dpi": 100,
            "savefig.dpi": 300,
        }
    )
    return plt


def _title(base, demo=False):
    """Add the demo note to a title when the figure is a demo output."""
    return f"{base}\n({DEMO_NOTE})" if demo else base


def _save(fig, out_dir, name, demo=False):
    """Save a figure as a 300 DPI PNG and a PDF. Returns the paths."""
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "demo_" if demo else ""
    png_path = out_dir / f"{prefix}{name}.png"
    pdf_path = out_dir / f"{prefix}{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [str(png_path), str(pdf_path)]


def _read_json(path):
    """Read a JSON file. Returns None when the file is missing or broken."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


# ----------------------------------------------------------------------
# Loaders: each one reads one real output file, or returns None.
# ----------------------------------------------------------------------


def load_history(run_dir):
    """Read history.csv from a run folder.

    Returns a dict with lists for epoch, train_loss, val_loss, and
    val_macro_f1, or None when the file is missing or empty.
    """
    path = Path(run_dir) / "history.csv"
    if not path.exists():
        return None
    epochs, train_loss, val_loss, val_f1 = [], [], [], []
    try:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epochs.append(int(row["epoch"]))
                train_loss.append(float(row["train_loss"]))
                val_loss.append(float(row["val_loss"]))
                val_f1.append(float(row["val_macro_f1"]))
    except (KeyError, ValueError, OSError):
        return None
    if not epochs:
        return None
    return {
        "epoch": epochs,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_macro_f1": val_f1,
    }


def load_test_metrics(run_dir):
    """Read test_metrics.json from a run folder. Returns a dict or None."""
    data = _read_json(Path(run_dir) / "test_metrics.json")
    if not isinstance(data, dict) or "confusion_matrix" not in data:
        return None
    return data


def load_test_predictions(run_dir):
    """Read test_predictions.json from a run folder.

    Returns (y_true, y_scores) where y_true is a list of class
    indices and y_scores is a list of per-class score lists, or None
    when the file is missing or has no usable rows.
    """
    data = _read_json(Path(run_dir) / "test_predictions.json")
    if not isinstance(data, list) or not data:
        return None
    y_true, y_scores = [], []
    for row in data:
        try:
            y_true.append(CLASSES.index(row["true"]))
            y_scores.append([float(s) for s in row["scores"]])
        except (KeyError, ValueError, TypeError):
            continue
    if not y_true:
        return None
    return y_true, y_scores


def load_explain_summary(explain_dir):
    """Read summary.json from an explain output folder. Returns a dict or None."""
    data = _read_json(Path(explain_dir) / "summary.json")
    if not isinstance(data, dict) or "per_method" not in data:
        return None
    return data


def load_profiles(profile_dir):
    """Read every profile_<model>.json in a folder.

    Returns a list of profile dicts, sorted by model name, or an
    empty list when the folder has no profile files.
    """
    profile_dir = Path(profile_dir)
    out = []
    if not profile_dir.exists():
        return out
    for path in sorted(profile_dir.glob("profile_*.json")):
        data = _read_json(path)
        if isinstance(data, dict) and "model" in data:
            out.append(data)
    return out


def load_demo_summary(demo_dir):
    """Read demo_summary.json from a teacher demo folder. Returns a dict or None."""
    data = _read_json(Path(demo_dir) / "demo_summary.json")
    if not isinstance(data, dict) or not data.get("synthetic"):
        return None
    return data


# ----------------------------------------------------------------------
# Curve maths: ROC and precision-recall, numpy only, no scikit-learn.
# ----------------------------------------------------------------------


def roc_curve_points(y_true_binary, scores):
    """One-vs-rest ROC points and AUC for one class.

    y_true_binary is a list of 0/1, scores a list of floats, same
    length. Returns (fpr, tpr, auc) as lists and a float. AUC is
    None when the class has no positive or no negative samples.
    """
    y = np.asarray(y_true_binary, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None, None, None
    # Group tied scores at one threshold, as scikit-learn does. Without
    # this, a constant score would give AUC 0.0 instead of 0.5.
    fpr = [0.0]
    tpr = [0.0]
    for threshold in sorted(set(s.tolist()), reverse=True):
        at_or_above = s >= threshold
        tpr.append(float(y[at_or_above].sum()) / n_pos)
        fpr.append(float((1 - y)[at_or_above].sum()) / n_neg)
    fpr.append(1.0)
    tpr.append(1.0)
    return fpr, tpr, _trapz(tpr, fpr)


def pr_curve_points(y_true_binary, scores):
    """One-vs-rest precision-recall points and average precision.

    Returns (recall, precision, average_precision). Average
    precision is None when the class has no positive samples.
    """
    y = np.asarray(y_true_binary, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    if n_pos == 0:
        return None, None, None
    # Group tied scores at one threshold, as scikit-learn does.
    recall = [0.0]
    precision = [1.0]
    average_precision = 0.0
    previous_recall = 0.0
    for threshold in sorted(set(s.tolist()), reverse=True):
        at_or_above = s >= threshold
        tp = int(y[at_or_above].sum())
        fp = int((1 - y)[at_or_above].sum())
        current_precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        current_recall = tp / n_pos
        average_precision += (current_recall - previous_recall) * current_precision
        previous_recall = current_recall
        recall.append(float(current_recall))
        precision.append(float(current_precision))
    return recall, precision, average_precision


def summarise_iou_across_seeds(summaries):
    """Mean and standard deviation of IoU across explain folders.

    summaries is a list of explain summary dicts, one per seed.
    Returns a dict: method -> {"mean": ..., "std": ..., "n": ...},
    plus the disc baseline under the key "disc_baseline".
    Methods with no usable value in any summary are left out.
    """
    values = {}
    for summary in summaries:
        for method in XAI_METHODS:
            entry = summary.get("per_method", {}).get(method, {})
            value = entry.get("overall_mean_iou_0.5")
            if value is None:
                continue
            values.setdefault(method, []).append(float(value))
        disc = summary.get("per_method", {}).get("gradcam", {}).get("disc_baseline_mean_iou")
        if disc is None:
            disc = summary.get("disc_baseline_mean_iou")
        if disc is not None:
            values.setdefault("disc_baseline", []).append(float(disc))
    out = {}
    for method, nums in values.items():
        mean = sum(nums) / len(nums)
        if len(nums) > 1:
            var = sum((v - mean) ** 2 for v in nums) / (len(nums) - 1)
            std = math.sqrt(var)
        else:
            std = 0.0
        out[method] = {"mean": mean, "std": std, "n": len(nums)}
    return out


# ----------------------------------------------------------------------
# Figure builders: each one takes loaded data and writes PNG + PDF.
# Each returns the list of written paths.
# ----------------------------------------------------------------------


def plot_training_curves(history, out_dir, demo=False):
    """Training and validation loss per epoch, plus validation macro F1.

    history is the dict from load_history. history.csv records no
    accuracy, so the second panel is validation macro F1, the
    validation score the training loop does record, and the figure
    says so in its note.
    """
    plt = _apply_style()
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train loss",
                 linestyle="-", marker="o", markevery=max(1, len(epochs) // 10))
    axes[0].plot(epochs, history["val_loss"], label="Validation loss",
                 linestyle="--", marker="s", markevery=max(1, len(epochs) // 10))
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss per epoch")
    axes[0].legend()
    best_epoch = epochs[int(np.argmax(history["val_macro_f1"]))]
    axes[1].plot(epochs, history["val_macro_f1"], label="Validation macro F1",
                 linestyle="-", marker="o", markevery=max(1, len(epochs) // 10))
    axes[1].axvline(best_epoch, color="black", linestyle=":", linewidth=1.2,
                    label=f"Best epoch: {best_epoch}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Validation macro F1 per epoch")
    axes[1].legend()
    fig.suptitle(_title("Training curves", demo), fontsize=12, fontweight="bold")
    fig.text(0.5, -0.02,
             "Note: history.csv records no accuracy, so the right panel shows "
             "validation macro F1, the validation score the training loop records.",
             ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    return _save(fig, out_dir, "training_curves", demo)


def plot_confusion_matrix(metrics, out_dir, demo=False):
    """Confusion matrix with per-class counts. Rows are true, columns predicted."""
    plt = _apply_style()
    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    num_classes = matrix.shape[0]
    labels = [CLASS_LABELS[i] for i in range(num_classes)]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    shown = ax.imshow(matrix, cmap="Greys", vmin=0)
    for i in range(num_classes):
        for j in range(num_classes):
            colour = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center",
                    color=colour, fontsize=12,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(num_classes))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticks(range(num_classes))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(_title("Confusion matrix (counts)", demo))
    fig.colorbar(shown, ax=ax, label="Images")
    fig.tight_layout()
    return _save(fig, out_dir, "confusion_matrix", demo)


def plot_roc_pr(y_true, y_scores, out_dir, demo=False):
    """One-vs-rest ROC curves with AUC, and precision-recall curves.

    y_true is a list of class indices, y_scores a list of per-class
    score lists. A class with no positive samples in the test set is
    left out and named in the figure note.
    """
    plt = _apply_style()
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    skipped = []
    for c in range(y_scores.shape[1]):
        binary = (y_true == c).astype(int)
        fpr, tpr, auc = roc_curve_points(binary.tolist(), y_scores[:, c].tolist())
        if auc is None:
            skipped.append(CLASS_LABELS[c])
            continue
        axes[0].plot(fpr, tpr, label=f"{CLASS_LABELS[c]} (AUC {auc:.2f})",
                     linestyle=LINE_STYLES[c % len(LINE_STYLES)],
                     marker=MARKERS[c % len(MARKERS)], markevery=0.1)
        recall, precision, ap = pr_curve_points(binary.tolist(), y_scores[:, c].tolist())
        axes[1].plot(recall, precision, label=f"{CLASS_LABELS[c]} (AP {ap:.2f})",
                     linestyle=LINE_STYLES[c % len(LINE_STYLES)],
                     marker=MARKERS[c % len(MARKERS)], markevery=0.1)
    axes[0].plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1.2, label="Chance")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves (one vs rest)")
    axes[0].legend(loc="lower right")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curves (one vs rest)")
    axes[1].legend(loc="lower left")
    fig.suptitle(_title("ROC and precision-recall curves", demo), fontsize=12, fontweight="bold")
    if skipped:
        fig.text(0.5, -0.02,
                 "Left out (no positive samples in the test set): " + ", ".join(skipped) + ".",
                 ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    return _save(fig, out_dir, "roc_pr_curves", demo)


def plot_per_class_bars(metrics, out_dir, demo=False):
    """Per-class precision, recall, and F1 as a grouped bar chart."""
    plt = _apply_style()
    per_class = metrics["per_class"]
    num_classes = len(per_class)
    labels = [CLASS_LABELS[s["class"]] for s in per_class]
    support = [s["support"] for s in per_class]
    values = {
        "Precision": [s["precision"] for s in per_class],
        "Recall": [s["recall"] for s in per_class],
        "F1": [s["f1"] for s in per_class],
    }
    x = np.arange(num_classes)
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, (name, vals) in enumerate(values.items()):
        bars = ax.bar(x + (k - 1) * width, vals, width, label=name,
                      color=GREYS[k], hatch=HATCHES[k], edgecolor="black", linewidth=0.8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{label}\n(n={n})" for label, n in zip(labels, support)])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.15)
    ax.set_title(_title("Per-class precision, recall, and F1", demo))
    ax.legend()
    fig.tight_layout()
    return _save(fig, out_dir, "per_class_metrics", demo)


def plot_iou_comparison(summaries, out_dir, demo=False):
    """Mean IoU at threshold 0.5 per XAI method, next to the disc baseline.

    summaries is a list of explain summary dicts, one per seed. With
    more than one, each bar is the mean across seeds and the error
    bar is the standard deviation. With one, the bar is that run's
    mean and no error bar is drawn.
    """
    plt = _apply_style()
    stats = summarise_iou_across_seeds(summaries)
    order = [m for m in list(XAI_METHODS) + ["disc_baseline"] if m in stats]
    labels = [XAI_LABELS.get(m, "Centred-disc baseline") for m in order]
    means = [stats[m]["mean"] for m in order]
    stds = [stats[m]["std"] if stats[m]["n"] > 1 else 0.0 for m in order]
    n_seeds = max((stats[m]["n"] for m in order), default=0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(order))
    bars = ax.bar(x, means, 0.6, yerr=stds if n_seeds > 1 else None,
                  capsize=6, color=[GREYS[i % len(GREYS)] for i in range(len(order))],
                  hatch=[HATCHES[i % len(HATCHES)] for i in range(len(order))],
                  edgecolor="black", linewidth=0.8, error_kw={"ecolor": "black", "elinewidth": 1.2})
    for bar, v in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean IoU at threshold 0.5")
    ax.set_ylim(0, 1.15)
    ax.set_title(_title("IoU comparison across XAI methods", demo))
    if n_seeds > 1:
        fig.text(0.5, -0.02,
                 f"Bars show the mean across {n_seeds} seeds, error bars show one "
                 "standard deviation. The disc is the centred-disc baseline.",
                 ha="center", fontsize=8, style="italic")
    else:
        fig.text(0.5, -0.02,
                 "One seed only, so no error bars are drawn. The disc is the "
                 "centred-disc baseline.",
                 ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    return _save(fig, out_dir, "iou_comparison", demo)


def plot_demo_iou(demo_summary, out_dir):
    """IoU bar chart for the teacher demo, from demo_summary.json.

    The demo runs Grad-CAM only and records no disc baseline, so the
    figure shows one Grad-CAM bar per model and says so. Always a
    demo figure: titles carry the demo note and file names start
    with "demo_".
    """
    plt = _apply_style()
    results = demo_summary.get("results", {})
    models = [k for k, r in results.items() if r.get("status") == "ran" and r.get("iou_0.5") is not None]
    if not models:
        return []
    values = [float(results[m]["iou_0.5"]) for m in models]
    labels = [MODEL_LABELS.get(m, m) for m in models]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(range(len(models)), values, 0.5,
                  color=[GREYS[i % len(GREYS)] for i in range(len(models))],
                  hatch=[HATCHES[i % len(HATCHES)] for i in range(len(models))],
                  edgecolor="black", linewidth=0.8)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("IoU at threshold 0.5 (Grad-CAM)")
    ax.set_ylim(0, 1.15)
    ax.set_title(_title("IoU comparison across XAI methods", demo=True))
    fig.text(0.5, -0.02,
             "Demo only: Grad-CAM ran on one synthetic image per model. "
             "Grad-CAM++ and EigenCAM did not run, and no disc baseline was recorded.",
             ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    return _save(fig, out_dir, "iou_comparison", demo=True)


def plot_profiling(profiles, out_dir, demo=False):
    """Parameters, GFLOPs, and latency for each model, side by side.

    profiles is a list of profile dicts from load_profiles. A model
    with no GFLOPs measurement gets a "not measured" note instead
    of a bar; the number is never guessed.
    """
    plt = _apply_style()
    profiles = sorted(profiles, key=lambda p: p["model"])
    names = [MODEL_LABELS.get(p["model"], p["model"]) for p in profiles]
    params = [p["parameters_millions"] for p in profiles]
    gflops = [p.get("gflops") for p in profiles]
    latency = [p["latency_ms_mean"] for p in profiles]
    latency_std = [p.get("latency_ms_std", 0.0) for p in profiles]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    x = np.arange(len(profiles))
    bars_params = axes[0].bar(x, params, 0.6, color=GREYS[1], hatch=HATCHES[0], edgecolor="black", linewidth=0.8)
    for bar, v in zip(bars_params, params):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02 * max(params),
                     f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[0].set_ylabel("Parameters (Millions)")
    axes[0].set_title("Parameters")
    bars_gflops = axes[1].bar(x, [g if g is not None else 0.0 for g in gflops], 0.6,
                            color=GREYS[2], hatch=HATCHES[1], edgecolor="black", linewidth=0.8)
    measured = [g for g in gflops if g is not None]
    gflops_top = max(measured) if measured else 1.0
    for bar, v in zip(bars_gflops, gflops):
        if v is None:
            axes[1].text(bar.get_x() + bar.get_width() / 2, 0.02 * gflops_top,
                         "not\nmeasured", ha="center", va="bottom", fontsize=8)
        else:
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02 * gflops_top,
                         f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].set_ylabel("GFLOPs")
    axes[1].set_title("GFLOPs (thop)")
    bars_latency = axes[2].bar(x, latency, 0.6, yerr=latency_std, capsize=5,
                             color=GREYS[3], hatch=HATCHES[2], edgecolor="black", linewidth=0.8,
                             error_kw={"ecolor": "black", "elinewidth": 1.2})
    for bar, v in zip(bars_latency, latency):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02 * max(latency),
                     f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=20, ha="right")
    axes[2].set_ylabel("Latency (ms per image)")
    axes[2].set_title("Latency, batch 1")
    device = profiles[0].get("device", "") if profiles else ""
    fig.suptitle(_title("Computational profiling", demo), fontsize=12, fontweight="bold")
    if device:
        fig.text(0.5, -0.02, f"Device: {device}. Latency error bars show one standard deviation.",
                 ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    return _save(fig, out_dir, "profiling", demo)


# ----------------------------------------------------------------------
# XAI overlay grid.
# ----------------------------------------------------------------------


def _to_pil(image):
    """Turn a numpy array or PIL image into a PIL RGB image."""
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        return Image.fromarray((arr * 255).astype("uint8") if arr.max() <= 1.0 else arr.astype("uint8"), mode="L").convert("RGB")
    if arr.max() <= 1.0:
        arr = (arr * 255).astype("uint8")
    return Image.fromarray(arr.astype("uint8")).convert("RGB")


def plot_xai_grid(samples, out_dir, demo=False):
    """One row per sample lesion, five columns side by side.

    samples is a list of dicts with:
      "label": row label, e.g. an image id with true and predicted class.
      "original": the lesion image, as a numpy array or PIL image.
      "mask": the ground-truth mask, a 0/1 array.
      "heatmaps": {method: 0-to-1 heatmap array, or None when not run}.
      "ious": {method: IoU at 0.5, or None}.
    Columns are: Original, Ground-truth mask, Grad-CAM, Grad-CAM++,
    EigenCAM. The heatmap panels reuse the blend from
    explainability/visualize.py, so no overlay code is copied here.
    A method that did not run shows "not run" in its cell.
    Returns the list of written paths, or [] when samples is empty.
    """
    if not samples:
        return []
    plt = _apply_style()
    from .explainability.visualize import _heatmap_overlay

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 5, figsize=(13, 3.0 * n_rows + 0.8))
    axes = np.atleast_2d(axes)
    column_titles = ["Original", "Ground-truth mask"] + [XAI_LABELS[m] for m in XAI_METHODS]
    for i, sample in enumerate(samples):
        original_pil = _to_pil(sample["original"])
        axes[i, 0].imshow(original_pil)
        axes[i, 0].set_ylabel(sample["label"], fontsize=9)
        axes[i, 1].imshow(np.asarray(sample["mask"]), cmap="gray", vmin=0, vmax=1)
        for k, method in enumerate(XAI_METHODS):
            ax = axes[i, 2 + k]
            heatmap = sample.get("heatmaps", {}).get(method)
            if heatmap is None:
                ax.set_facecolor("#eeeeee")
                ax.text(0.5, 0.5, "not run", ha="center", va="center", fontsize=10)
            else:
                ax.imshow(_heatmap_overlay(original_pil, heatmap))
                iou = sample.get("ious", {}).get(method)
                if iou is not None:
                    ax.set_xlabel(f"IoU 0.5: {iou:.3f}", fontsize=9)
        for j in range(5):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(column_titles[j], fontsize=10)
    fig.suptitle(_title("XAI overlay grid", demo), fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "xai_overlay_grid", demo)


def samples_from_demo(demo_dir):
    """Build grid samples from a teacher demo folder.

    One row per model that ran, all showing the same synthetic
    image and mask, with that model's Grad-CAM heatmap. The demo
    saves each heatmap as heatmap_<model>.npy. Returns a list of
    sample dicts, or [] when the demo files are missing.
    """
    demo_dir = Path(demo_dir)
    summary = load_demo_summary(demo_dir)
    image_path = demo_dir / "demo_image.png"
    mask_path = demo_dir / "demo_mask.png"
    if summary is None or not image_path.exists() or not mask_path.exists():
        return []
    from PIL import Image

    original = Image.open(image_path).convert("RGB")
    mask = (np.asarray(Image.open(mask_path).convert("L")) > 127).astype(int)
    samples = []
    for model_key, result in summary.get("results", {}).items():
        if result.get("status") != "ran":
            continue
        heatmap_path = demo_dir / f"heatmap_{model_key}.npy"
        if not heatmap_path.exists():
            continue
        heatmap = np.load(heatmap_path)
        label = f"{MODEL_LABELS.get(model_key, model_key)}\ntrue: synthetic lesion"
        samples.append(
            {
                "label": label,
                "original": original,
                "mask": mask,
                "heatmaps": {"gradcam": heatmap, "gradcam_plus": None, "eigencam": None},
                "ious": {"gradcam": result.get("iou_0.5"), "gradcam_plus": None, "eigencam": None},
            }
        )
    return samples


def samples_from_explain(run_dir, explain_dir, manifest_path, device="cpu"):
    """Build grid samples for a real run, by re-running the XAI methods.

    Picks up to four sample lesions from per_image_iou.csv: the two
    lowest and the two highest Grad-CAM IoU images. Loads the model
    from the run folder, runs Grad-CAM, Grad-CAM++, and EigenCAM on
    each sample with the same functions the `explain` command uses,
    and returns sample dicts for plot_xai_grid.
    Returns (samples, error): samples is a list (possibly empty) and
    error is None on success or a short message saying why no
    samples could be made. Needs torch, a checkpoint, and the
    manifest; when any of those is missing, no samples are made and
    no fake heatmap is substituted.
    """
    from .explainability.evaluate import _load_image_and_mask, _method_predict_functions
    from .explainability.iou import compute_iou_for_heatmap
    from .data.manifest import load_manifest

    explain_dir = Path(explain_dir)
    csv_path = explain_dir / "per_image_iou.csv"
    if not csv_path.exists():
        return [], f"no per_image_iou.csv in {explain_dir}"
    rows = []
    try:
        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    iou = row.get("gradcam_iou_0.5")
                    rows.append((row, float(iou) if iou not in (None, "") else None))
                except (TypeError, ValueError):
                    continue
    except OSError as exc:
        return [], f"cannot read {csv_path}: {exc}"
    scored = [r for r in rows if r[1] is not None]
    if not scored:
        return [], f"no Grad-CAM IoU values in {csv_path}"
    scored.sort(key=lambda r: r[1])
    picked = scored[:2] + scored[-2:]
    seen = set()
    chosen = []
    for row, _ in picked:
        if row["image_id"] not in seen:
            seen.add(row["image_id"])
            chosen.append(row)
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return [], f"manifest not found: {manifest_path}"
    try:
        from .inference import load_model_bundle

        model, _info = load_model_bundle(run_dir, device=device)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        return [], f"cannot load the model from {run_dir}: {exc}"
    try:
        manifest_rows = {r["image_id"]: r for r in load_manifest(manifest_path)}
        explain_fns = _method_predict_functions(XAI_METHODS)
    except (ImportError, ValueError) as exc:
        return [], f"cannot load the explainability code: {exc}"
    base_dir = manifest_path.parent
    samples = []
    for row in chosen:
        manifest_row = manifest_rows.get(row["image_id"])
        if manifest_row is None or not manifest_row.get("mask_path"):
            continue
        image_path = base_dir / manifest_row["image_path"]
        mask_path = base_dir / manifest_row["mask_path"]
        if not image_path.exists() or not mask_path.exists():
            continue
        tensor, original, mask = _load_image_and_mask(image_path, mask_path)
        heatmaps, ious = {}, {}
        for method, fn in explain_fns.items():
            try:
                heatmaps[method] = fn(model, tensor)["heatmap"]
                ious[method] = round(float(compute_iou_for_heatmap(heatmaps[method], mask)["iou_0.5"]), 4)
            except (RuntimeError, ValueError):
                heatmaps[method] = None
                ious[method] = None
        samples.append(
            {
                "label": f"{row['image_id']}\ntrue: {row['true_class']} | pred: {row['pred_class']}",
                "original": original,
                "mask": mask,
                "heatmaps": heatmaps,
                "ious": ious,
            }
        )
    if not samples:
        return [], "no sample images could be loaded from the manifest"
    return samples, None


# ----------------------------------------------------------------------
# Orchestrator: build every figure the inputs support.
# ----------------------------------------------------------------------


def _made(paths):
    return {"status": "made", "paths": list(paths)}


def _skipped(reason):
    return {"status": "skipped", "reason": reason}


def _discover_explain_dirs(run_dirs):
    """Find explain folders next to the run folders.

    A run at artifacts/runs/<name> has its explain output at
    artifacts/explain/<name>. Returns the folders that exist.
    """
    found = []
    for run_dir in run_dirs:
        candidate = Path(run_dir).parent.parent / "explain" / Path(run_dir).name
        if (candidate / "summary.json").exists():
            found.append(candidate)
    return found


def write_demo_readme(out_dir):
    """Write a README saying the figures in this folder are demo outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text = (
        "# Demo figures\n\n"
        "These figures were made from the synthetic teacher demo, not from\n"
        "real ISIC images and not from a trained model. They prove the\n"
        "figures code runs. They are not project results. Do not quote\n"
        "any number from these figures as a result.\n"
    )
    (out_dir / "README.md").write_text(text, encoding="utf-8")
    return str(out_dir / "README.md")


def build_all_figures(run_dirs, out_dir, explain_dirs=None, profile_dir=None,
                      manifest=None, demo=False):
    """Build every figure the given run outputs support.

    Args:
        run_dirs: one or more run folders. The first one is the
            primary run: its history, test metrics, and predictions
            are used for the single-run figures.
        out_dir: folder for the PNG and PDF files.
        explain_dirs: explain output folders, one per seed. When
            None, they are looked up next to the run folders
            (artifacts/explain/<run name>).
        profile_dir: folder with profile_<model>.json files. When
            None, artifacts/profile next to the run folders is used.
        manifest: split manifest CSV, used to find sample images
            for the XAI grid. Image and mask paths in the manifest
            are relative to the manifest folder, as in `explain`.
            When None, data/split_manifest.csv is used when it exists.
        demo: True when run_dirs are teacher demo folders. Demo
            figures are labelled as demo outputs.

    Returns a report dict: figure name -> {"status": "made",
    "paths": [...]} or {"status": "skipped", "reason": "..."}.
    A missing input never raises here; it is reported as skipped.
    """
    run_dirs = [Path(r) for r in run_dirs]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    primary = run_dirs[0]

    if demo:
        demo_summary = load_demo_summary(primary)
        if demo_summary is None:
            report["iou_comparison"] = _skipped(f"no demo_summary.json in {primary}")
            report["xai_overlay_grid"] = _skipped(f"no demo_summary.json in {primary}")
        else:
            paths = plot_demo_iou(demo_summary, out_dir)
            report["iou_comparison"] = _made(paths) if paths else _skipped("no Grad-CAM IoU values in the demo summary")
            samples = samples_from_demo(primary)
            if samples:
                report["xai_overlay_grid"] = _made(plot_xai_grid(samples, out_dir, demo=True))
            else:
                report["xai_overlay_grid"] = _skipped(
                    f"no demo image, mask, or heatmap files in {primary} (re-run the demo first)")
        for name in ("training_curves", "confusion_matrix", "roc_pr_curves", "per_class_metrics", "profiling"):
            report[name] = _skipped("the teacher demo writes no training history, test metrics, or profiles")
        write_demo_readme(out_dir)
        return report

    history = load_history(primary)
    if history is None:
        report["training_curves"] = _skipped(f"no history.csv in {primary}")
    else:
        report["training_curves"] = _made(plot_training_curves(history, out_dir))

    metrics = load_test_metrics(primary)
    if metrics is None:
        report["confusion_matrix"] = _skipped(f"no test_metrics.json in {primary}")
        report["per_class_metrics"] = _skipped(f"no test_metrics.json in {primary}")
    else:
        report["confusion_matrix"] = _made(plot_confusion_matrix(metrics, out_dir))
        report["per_class_metrics"] = _made(plot_per_class_bars(metrics, out_dir))

    predictions = load_test_predictions(primary)
    if predictions is None:
        report["roc_pr_curves"] = _skipped(f"no test_predictions.json in {primary}")
    else:
        y_true, y_scores = predictions
        report["roc_pr_curves"] = _made(plot_roc_pr(y_true, y_scores, out_dir))

    if explain_dirs is None:
        explain_dirs = _discover_explain_dirs(run_dirs)
    summaries = [s for s in (load_explain_summary(d) for d in explain_dirs) if s is not None]
    if not summaries:
        wanted = ", ".join(str(d) for d in explain_dirs) if explain_dirs else "artifacts/explain/<run name>"
        report["iou_comparison"] = _skipped(f"no explain summary.json found in {wanted}")
    else:
        report["iou_comparison"] = _made(plot_iou_comparison(summaries, out_dir))

    if profile_dir is None:
        profile_dir = primary.parent.parent / "profile"
    profiles = load_profiles(profile_dir)
    if not profiles:
        report["profiling"] = _skipped(f"no profile_<model>.json files in {profile_dir}")
    else:
        report["profiling"] = _made(plot_profiling(profiles, out_dir))

    manifest_path = Path(manifest) if manifest else Path("data/split_manifest.csv")
    explain_for_grid = Path(explain_dirs[0]) if explain_dirs else None
    if explain_for_grid is None:
        report["xai_overlay_grid"] = _skipped("no explain folder found, so no sample images could be picked")
    elif not manifest_path.exists():
        report["xai_overlay_grid"] = _skipped(f"no manifest at {manifest_path}; pass --manifest to build the grid")
    else:
        try:
            samples, error = samples_from_explain(primary, explain_for_grid, manifest_path)
        except ImportError as exc:
            samples, error = [], f"torch is not installed, so heatmaps cannot be computed: {exc}"
        if not samples:
            report["xai_overlay_grid"] = _skipped(error or "no grid samples could be made")
        else:
            report["xai_overlay_grid"] = _made(plot_xai_grid(samples, out_dir))
    return report
