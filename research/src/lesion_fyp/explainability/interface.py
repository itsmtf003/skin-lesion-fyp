"""Grad-CAM, Grad-CAM++, EigenCAM, and IoU interface spec. Milestone 3 is now built.

Target layers, from the complete plan:
- EfficientNet-B0: final selected convolutional feature layer (conv_head).
- ViT: normalisation before the last attention block (blocks[-1].norm1).
- Hybrid: convolutional refinement layer (refinement[0], B x 256 x 7 x 7).

Rules, fixed here so they cannot drift later:
- All three methods run on the SAME images, the SAME cohort, and the
  SAME threshold policy, so the comparison is fair.
- Grad-CAM is made from a class logit, with gradient tracking on, even in eval mode.
- Grad-CAM++ uses second- and third-order gradients at the same target layer.
- EigenCAM is class-independent: it uses the first principal component of
  the activations, no gradient and no class score.
- The heatmap is normalised to 0 to 1, resized to the mask coordinates, and
  pixels at or above 0.5 become the attribution mask. 0.5 is the primary threshold.
- 0.3 and 0.7 are reported only as a predefined sensitivity check.
- IoU = pixels in both masks / pixels in either mask. A flat or all-zero CAM
  is an empty mask and gets IoU 0 for a non-empty lesion.
- Every CAM IoU is reported next to the centred-disc baseline: a fixed
  disc centred on the image, covering the same area as the reference mask.
  A method that scores below the disc has not beaten a trivial baseline.
- The same valid annotated cohort is used for all 3 models.
- The primary target is the predicted class. Results are grouped by true diagnosis,
  with correct and incorrect predictions reported separately.
- IoU measures spatial overlap. It does not prove the model is right, or that
  a heatmap is a diagnosis. CAM masks are not lesion segmentations.

The real code lives in gradcam.py, gradcam_plus.py, eigencam.py, and iou.py.
This file only keeps the policy constants and re-exports them, so old imports still work.
"""
from dataclasses import dataclass

from .iou import PRIMARY_THRESHOLD, SENSITIVITY_THRESHOLDS, compute_iou

CAM_TARGETS = {
    "efficientnet_b0": "conv_head (final convolutional feature layer, B x 1280 x 7 x 7)",
    "vit_small": "blocks[-1].norm1 (normalisation before the last attention block)",
    "hybrid": "refinement[0] (convolutional refinement layer, B x 256 x 7 x 7)",
}

# The three XAI methods, always evaluated together on the same cohort.
XAI_METHODS = ("gradcam", "gradcam_plus", "eigencam")

__all__ = [
    "CAM_TARGETS",
    "XAI_METHODS",
    "GradCamRequest",
    "PRIMARY_THRESHOLD",
    "SENSITIVITY_THRESHOLDS",
    "compute_iou",
    "iou_threshold_policy",
]


@dataclass
class GradCamRequest:
    """One Grad-CAM request."""

    model_name: str
    image_id: str
    target_class: int
    target_layer: str = ""


def iou_threshold_policy():
    """Return the fixed threshold policy. No threshold is chosen at run time."""
    return {"primary": PRIMARY_THRESHOLD, "sensitivity": list(SENSITIVITY_THRESHOLDS)}
