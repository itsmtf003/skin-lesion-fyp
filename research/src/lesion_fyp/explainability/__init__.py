"""Explainability: Grad-CAM, Grad-CAM++, EigenCAM, and IoU. Milestone 3, built.

gradcam.py, gradcam_plus.py, and eigencam.py are the real XAI code.
iou.py holds thresholding, IoU, and the centred-disc baseline.
interface.py keeps the policy constants. visualize.py saves overlay
pictures. evaluate.py runs a whole cohort for one model, with all
three methods on the same images.

The torch-dependent modules (gradcam, gradcam_plus, eigencam) are
loaded lazily, so the pure-Python IoU code keeps working on a machine
without torch. Importing them raises ImportError if torch is missing.
"""
from .interface import CAM_TARGETS, XAI_METHODS, GradCamRequest, compute_iou, iou_threshold_policy
from .iou import (
    PRIMARY_THRESHOLD,
    SENSITIVITY_THRESHOLDS,
    compute_iou_for_heatmap,
    disc_baseline_iou,
    disc_baseline_mask,
    evaluate_cohort,
    heatmap_to_mask,
    validate_reference_mask,
)

__all__ = [
    "CAM_TARGETS",
    "XAI_METHODS",
    "GradCamRequest",
    "PRIMARY_THRESHOLD",
    "SENSITIVITY_THRESHOLDS",
    "compute_iou",
    "compute_iou_for_heatmap",
    "disc_baseline_iou",
    "disc_baseline_mask",
    "evaluate_cohort",
    "generate_eigencam",
    "generate_gradcam",
    "generate_gradcam_plus",
    "heatmap_to_mask",
    "iou_threshold_policy",
    "predict_and_explain",
    "predict_and_explain_eigencam",
    "predict_and_explain_plus",
    "validate_reference_mask",
]

_LAZY = {
    "generate_gradcam": (".gradcam", "generate_gradcam"),
    "predict_and_explain": (".gradcam", "predict_and_explain"),
    "generate_gradcam_plus": (".gradcam_plus", "generate_gradcam_plus"),
    "predict_and_explain_plus": (".gradcam_plus", "predict_and_explain_plus"),
    "generate_eigencam": (".eigencam", "generate_eigencam"),
    "predict_and_explain_eigencam": (".eigencam", "predict_and_explain_eigencam"),
}


def __getattr__(name):
    """Lazy-load the torch-dependent XAI functions on first use."""
    if name in _LAZY:
        import importlib

        module_name, attr = _LAZY[name]
        module = importlib.import_module(module_name, __package__)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
