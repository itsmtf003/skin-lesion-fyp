"""Metric tests. Known answers only, no real data."""
from lesion_fyp.evaluation.metrics import (
    accuracy_score,
    classification_report_dict,
    confusion_matrix_list,
    macro_f1_score,
    mean_std_across_seeds,
    per_class_scores,
)
from lesion_fyp.explainability.interface import compute_iou


def test_accuracy_perfect_and_zero():
    assert accuracy_score([0, 1, 2], [0, 1, 2]) == 1.0
    assert accuracy_score([0, 1, 2], [1, 2, 0]) == 0.0
    assert accuracy_score([], []) == 0.0


def test_confusion_matrix_known_answer():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    assert confusion_matrix_list(y_true, y_pred, num_classes=3) == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_four_class_confusion_matrix_and_macro_f1():
    # The project now has 4 classes. Perfect 4-class predictions give macro F1 1.0.
    y_true = [0, 1, 2, 3]
    y_pred = [0, 1, 2, 3]
    assert macro_f1_score(y_true, y_pred, num_classes=4) == 1.0
    assert confusion_matrix_list(y_true, y_pred, num_classes=4) == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    report = classification_report_dict(y_true, y_pred, num_classes=4)
    assert report["accuracy"] == 1.0
    assert report["macro_f1"] == 1.0
    assert report["support_total"] == 4


def test_macro_f1_known_answer():
    # Perfect predictions give macro F1 1.0. These are 3-class known answers,
    # so num_classes is passed explicitly.
    assert macro_f1_score([0, 1, 2], [0, 1, 2], num_classes=3) == 1.0
    # All wrong gives 0.0.
    assert macro_f1_score([0, 1, 2], [1, 2, 0], num_classes=3) == 0.0


def test_per_class_scores_support():
    scores = per_class_scores([0, 0, 1], [0, 1, 1], num_classes=3)
    assert scores[0]["support"] == 2
    assert scores[1]["support"] == 1
    assert scores[2]["support"] == 0


def test_classification_report():
    report = classification_report_dict([0, 1, 2], [0, 1, 2], num_classes=3)
    assert report["accuracy"] == 1.0
    assert report["macro_f1"] == 1.0
    assert report["support_total"] == 3


def test_mean_std_across_seeds():
    result = mean_std_across_seeds([0.80, 0.82, 0.84])
    assert result["mean"] == 0.82
    assert result["n"] == 3
    assert result["std"] > 0


def test_iou_perfect_and_disjoint():
    perfect_a = [[1, 1], [0, 1]]
    assert compute_iou(perfect_a, perfect_a) == 1.0
    assert compute_iou([[1, 0], [0, 0]], [[0, 1], [0, 0]]) == 0.0
    # 30 overlapping pixels out of 60 in the union gives 0.5.
    # Small version: 1 overlap out of 2 in the union gives 0.5.
    assert compute_iou([[1, 0]], [[1, 1]]) == 0.5
    # Empty attribution mask gets 0 for a non-empty reference.
    assert compute_iou([[0, 0]], [[1, 0]]) == 0.0
