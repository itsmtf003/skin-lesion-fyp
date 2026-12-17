"""IoU tests. Pure Python, no torch needed. Known answers only."""
import pytest

from lesion_fyp.explainability.iou import (
    compute_iou,
    compute_iou_for_heatmap,
    disc_baseline_iou,
    disc_baseline_mask,
    evaluate_cohort,
    heatmap_to_mask,
    validate_reference_mask,
)


def test_perfect_overlap_is_one():
    a = [[1, 1], [0, 0]]
    b = [[1, 1], [0, 0]]
    assert compute_iou(a, b) == 1.0


def test_disjoint_is_zero():
    a = [[1, 0], [0, 0]]
    b = [[0, 1], [0, 0]]
    assert compute_iou(a, b) == 0.0


def test_half_overlap_is_half():
    # Intersection 1, union 2, IoU 0.5.
    a = [[1, 1], [0, 0]]
    b = [[1, 0], [0, 0]]
    assert compute_iou(a, b) == 0.5


def test_empty_attribution_is_zero():
    a = [[0, 0], [0, 0]]
    b = [[1, 1], [0, 0]]
    assert compute_iou(a, b) == 0.0


def test_empty_union_is_zero():
    assert compute_iou([[0, 0], [0, 0]], [[0, 0], [0, 0]]) == 0.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_iou([[1, 0]], [[1, 0], [0, 1]])


def test_heatmap_to_mask_threshold():
    heat = [[0.2, 0.6], [0.5, 0.9]]
    mask = heatmap_to_mask(heat, threshold=0.5)
    assert mask.tolist() == [[0, 1], [1, 1]]


def test_validate_reference_mask():
    assert validate_reference_mask([[1, 0], [0, 0]]) == (True, "")
    assert validate_reference_mask([[0, 0], [0, 0]])[0] is False
    assert validate_reference_mask([[2, 0], [0, 0]])[0] is False


def test_iou_for_heatmap_thresholds():
    heat = [[0.9, 0.9, 0.1], [0.9, 0.1, 0.1], [0.1, 0.1, 0.1]]
    ref = [[1, 1, 0], [1, 0, 0], [0, 0, 0]]
    out = compute_iou_for_heatmap(heat, ref)
    assert out["iou_0.5"] == 1.0
    assert out["reference_area"] == pytest.approx(3 / 9)
    assert out["full_image_baseline"] == pytest.approx(3 / 9)


def test_invalid_reference_mask_raises():
    with pytest.raises(ValueError):
        compute_iou_for_heatmap([[0.9, 0.1]], [[0, 0]])


def test_evaluate_cohort_summary():
    rows = [
        {"image_id": "a", "true_class": "melanoma", "pred_class": "melanoma", "correct": True, "iou_0.5": 0.8, "iou_0.3": 0.9, "iou_0.7": 0.6, "reference_area": 0.2},
        {"image_id": "b", "true_class": "nevus", "pred_class": "melanoma", "correct": False, "iou_0.5": 0.4, "iou_0.3": 0.5, "iou_0.7": 0.2, "reference_area": 0.3},
    ]
    summary = evaluate_cohort(rows)
    assert summary["n"] == 2
    assert summary["overall_mean_iou_0.5"] == pytest.approx(0.6)
    assert summary["per_class_mean_iou_0.5"] == {"melanoma": 0.8, "nevus": 0.4}
    assert summary["class_balanced_mean_iou_0.5"] == pytest.approx(0.6)
    assert summary["correct_mean_iou_0.5"] == pytest.approx(0.8)
    assert summary["incorrect_mean_iou_0.5"] == pytest.approx(0.4)
    assert summary["full_image_baseline_mean"] == pytest.approx(0.25)


def test_evaluate_cohort_empty():
    summary = evaluate_cohort([])
    assert summary["n"] == 0


def test_disc_baseline_centred_same_area():
    # 4x4 mask, lesion is the top-left 2x2 block (area 4).
    # The disc covers the same area (4 pixels) around the centre.
    import numpy as np

    ref = [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    disc = disc_baseline_mask(ref)
    area = int((np.asarray(disc) > 0).sum())
    assert area == 4
    # The disc is centred, so it overlaps the corner lesion only partly.
    iou = disc_baseline_iou(ref)
    assert 0.0 < iou < 1.0


def test_disc_baseline_perfect_when_mask_is_centred_disc():
    # A mask that IS a centred disc of the same area scores IoU 1.0.
    ref = [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
    assert disc_baseline_iou(ref) == pytest.approx(1.0)


def test_iou_for_heatmap_includes_disc_baseline():
    heat = [[0.9, 0.9, 0.1], [0.9, 0.1, 0.1], [0.1, 0.1, 0.1]]
    ref = [[1, 1, 0], [1, 0, 0], [0, 0, 0]]
    out = compute_iou_for_heatmap(heat, ref)
    assert out["iou_0.5"] == 1.0
    assert "disc_baseline_iou" in out
    assert 0.0 <= out["disc_baseline_iou"] <= 1.0


def test_evaluate_cohort_includes_disc_baseline_mean():
    rows = [
        {"image_id": "a", "true_class": "melanoma", "pred_class": "melanoma", "correct": True, "iou_0.5": 0.8, "iou_0.3": 0.9, "iou_0.7": 0.6, "reference_area": 0.2, "disc_baseline_iou": 0.5},
        {"image_id": "b", "true_class": "nevus", "pred_class": "melanoma", "correct": False, "iou_0.5": 0.4, "iou_0.3": 0.5, "iou_0.7": 0.2, "reference_area": 0.3, "disc_baseline_iou": 0.3},
    ]
    summary = evaluate_cohort(rows)
    assert summary["disc_baseline_mean_iou"] == pytest.approx(0.4)
