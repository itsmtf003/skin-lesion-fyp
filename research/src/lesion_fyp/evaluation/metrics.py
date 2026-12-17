"""Classification metrics.

All functions take plain lists, not tensors, so they can be tested without
torch and without real data. Scores are used for training only when the
model is in evaluation mode; the Grad-CAM pass needs autograd, so it is
kept separate in Milestone 3.
"""
import math


def accuracy_score(y_true, y_pred):
    """Fraction correct. Returns 0.0 for an empty list."""
    if not y_true:
        return 0.0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)


def _per_class_counts(y_true, y_pred, num_classes=4):
    """Return (true_pos, false_pos, false_neg, support) per class."""
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    support = [0] * num_classes
    for true, pred in zip(y_true, y_pred):
        support[int(true)] += 1
        if true == pred:
            tp[int(true)] += 1
        else:
            fp[int(pred)] += 1
            fn[int(true)] += 1
    return tp, fp, fn, support


def per_class_scores(y_true, y_pred, num_classes=4):
    """Per-class precision, recall, F1, and support. Returns a list of dicts."""
    tp, fp, fn, support = _per_class_counts(y_true, y_pred, num_classes)
    out = []
    for c in range(num_classes):
        precision = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        recall = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        out.append(
            {"class": c, "precision": precision, "recall": recall, "f1": f1, "support": support[c]}
        )
    return out


def macro_f1_score(y_true, y_pred, num_classes=4):
    """Mean F1 across classes. This is the primary selection metric."""
    scores = per_class_scores(y_true, y_pred, num_classes)
    if not scores:
        return 0.0
    return sum(s["f1"] for s in scores) / len(scores)


def _macro(values):
    return sum(values) / len(values) if values else 0.0


def classification_report_dict(y_true, y_pred, num_classes=4):
    """Full report: accuracy, macro precision, recall, F1, per-class scores."""
    scores = per_class_scores(y_true, y_pred, num_classes)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": _macro([s["precision"] for s in scores]),
        "macro_recall": _macro([s["recall"] for s in scores]),
        "macro_f1": _macro([s["f1"] for s in scores]),
        "per_class": scores,
        "support_total": len(y_true),
    }


def confusion_matrix_list(y_true, y_pred, num_classes=4):
    """Confusion matrix as a list of lists. Rows are true, columns are predicted."""
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for true, pred in zip(y_true, y_pred):
        matrix[int(true)][int(pred)] += 1
    return matrix


def roc_auc_ovr(y_true, y_scores, num_classes=4):
    """One-vs-rest ROC-AUC per class. Returns a dict class -> score or None.

    y_scores is a list of lists, one score list per sample, in class order.
    If a class is absent from y_true, its score is None, with the reason
    recorded by the caller. Returns an empty dict if sklearn is missing.
    """
    try:
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import label_binarize
    except ImportError:
        return {}
    if not y_true:
        return {c: None for c in range(num_classes)}
    try:
        binary = label_binarize(y_true, classes=list(range(num_classes)))
        out = {}
        for c in range(num_classes):
            if len(set(y_true)) < 2 or binary[:, c].sum() in (0, len(y_true)):
                out[c] = None
            else:
                out[c] = float(roc_auc_score(binary[:, c], [row[c] for row in y_scores]))
        return out
    except Exception:
        return {c: None for c in range(num_classes)}


def mean_std_across_seeds(values):
    """Mean and standard deviation across seeds. Values is a list of floats.

    Report this for every final metric, so run-to-run variation is visible.
    Do not confuse it with an image-level confidence interval.
    """
    if not values:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    mean = sum(values) / len(values)
    if len(values) < 2:
        return {"mean": mean, "std": 0.0, "n": len(values)}
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return {"mean": mean, "std": math.sqrt(var), "n": len(values)}
