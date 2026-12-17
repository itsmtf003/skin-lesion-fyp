"""IoU: overlap between a Grad-CAM heatmap and a real lesion mask.

IoU = pixels in both masks / pixels in either mask.
Example: 30 pixels overlap, 60 pixels in total, IoU is 0.50.
This is an arithmetic example, not a result.

Rules, fixed by the plan:
- Primary threshold is 0.5. Heatmap pixels at or above 0.5 become the
  attribution mask. 0.3 and 0.7 are a sensitivity check only.
- An empty attribution mask with a non-empty reference mask gets IoU 0.0.
- An empty or invalid reference mask is excluded, with a count and a
  reason. It is never counted as IoU 0 in silence.
- The same annotated cohort is used for all 3 models and all 3 XAI methods.
- Every CAM IoU is reported next to the centred-disc baseline (see
  disc_baseline_iou). A CAM that scores below a fixed disc centred on the
  image has not beaten a trivial baseline. In J Clin Med 2026 the disc
  baseline was 0.4745, above Grad-CAM 0.2531 and Grad-CAM++ 0.3512.
- IoU measures spatial overlap only. It does not prove the model is
  right, and it does not prove a heatmap is a diagnosis.

These functions use numpy when it is available, and plain lists when
it is not, so the IoU tests run even without torch.
"""
import math

PRIMARY_THRESHOLD = 0.5
SENSITIVITY_THRESHOLDS = (0.3, 0.7)


def _to_binary_list(mask):
    """Flatten a mask to a list of 0/1 ints. Accepts numpy arrays or lists."""
    try:
        import numpy as np

        arr = np.asarray(mask)
        return [int(bool(v)) for v in arr.reshape(-1).tolist()]
    except ImportError:
        flat = []
        if isinstance(mask, (list, tuple)):
            for row in mask:
                if isinstance(row, (list, tuple)):
                    flat.extend(int(bool(v)) for v in row)
                else:
                    flat.append(int(bool(row)))
        else:
            flat.append(int(bool(mask)))
        return flat


def _to_float_list(heatmap):
    try:
        import numpy as np

        arr = np.asarray(heatmap, dtype=float)
        return arr.reshape(-1).tolist(), tuple(arr.shape)
    except ImportError:
        flat = []
        if isinstance(heatmap, (list, tuple)):
            for row in heatmap:
                if isinstance(row, (list, tuple)):
                    flat.extend(float(v) for v in row)
                else:
                    flat.append(float(row))
        else:
            flat.append(float(heatmap))
        return flat, (len(flat),)


def validate_reference_mask(mask):
    """Check a reference mask. Returns (valid, reason).

    A mask is valid if it is not empty, has at least one lesion pixel,
    and is binary (0 or 1 only). Invalid masks are excluded from IoU.
    """
    try:
        import numpy as np

        arr = np.asarray(mask)
        if arr.size == 0:
            return False, "empty mask"
        values = set(np.unique(arr).tolist())
        if not values.issubset({0, 1, 0.0, 1.0, False, True}):
            return False, "mask is not binary"
        if int((arr > 0).sum()) == 0:
            return False, "mask has no lesion pixels"
        return True, ""
    except ImportError:
        flat = _to_binary_list(mask)
        if not flat:
            return False, "empty mask"
        if sum(flat) == 0:
            return False, "mask has no lesion pixels"
        return True, ""


def heatmap_to_mask(heatmap, threshold=PRIMARY_THRESHOLD):
    """Turn a heatmap into a binary attribution mask.

    Pixels at or above the threshold become 1, the rest become 0.
    Returns a numpy array of 0/1 ints with the same shape, if numpy is
    available, else a nested list with the same shape.
    """
    try:
        import numpy as np

        arr = np.asarray(heatmap, dtype=float)
        return (arr >= float(threshold)).astype(int)
    except ImportError:
        if isinstance(heatmap, (list, tuple)):
            return [[1 if float(v) >= threshold else 0 for v in row] if isinstance(row, (list, tuple)) else [1 if float(row) >= threshold else 0] for row in heatmap]
        return 1 if float(heatmap) >= threshold else 0


def compute_iou(attribution_mask, reference_mask):
    """IoU for two binary masks. Returns a float in 0 to 1.

    Returns 0.0 if the union is empty, and 0.0 if the attribution mask
    is empty while the reference mask is not empty. Raises ValueError
    if the masks have different numbers of pixels.
    """
    flat_a = _to_binary_list(attribution_mask)
    flat_b = _to_binary_list(reference_mask)
    if len(flat_a) != len(flat_b):
        raise ValueError(f"Masks must have the same number of pixels, got {len(flat_a)} and {len(flat_b)}")
    intersection = sum(1 for a, b in zip(flat_a, flat_b) if a == 1 and b == 1)
    union = sum(1 for a, b in zip(flat_a, flat_b) if a == 1 or b == 1)
    if union == 0:
        return 0.0
    return intersection / union


def disc_baseline_mask(reference_mask):
    """Build the centred-disc baseline mask for a reference mask.

    The disc is centred on the image centre and covers the same area
    (same number of lesion pixels) as the reference mask. Its radius is
    sqrt(area / pi). The disc uses no model and no image content, so it
    is a trivial baseline: any CAM method should beat it to be useful.
    Returns a numpy array of 0/1 ints with the same shape, if numpy is
    available, else a nested list with the same shape.
    """
    try:
        import numpy as np

        ref = np.asarray(reference_mask)
        h, w = ref.shape[:2]
        area = int((ref > 0).sum())
        radius = math.sqrt(area / math.pi) if area > 0 else 0.0
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
        return (dist2 <= radius * radius).astype(int)
    except ImportError:
        ref = _to_binary_list(reference_mask)
        n = len(ref)
        side = int(round(math.sqrt(n))) if n else 0
        area = sum(ref)
        radius = math.sqrt(area / math.pi) if area > 0 else 0.0
        cy = cx = (side - 1) / 2.0
        out = []
        for y in range(side):
            row = []
            for x in range(side):
                row.append(1 if (y - cy) ** 2 + (x - cx) ** 2 <= radius * radius else 0)
            out.append(row)
        return out


def disc_baseline_iou(reference_mask):
    """IoU of the centred-disc baseline against the reference mask.

    Same area as the reference mask, fixed position (image centre).
    Report this next to every CAM IoU. Raises ValueError if the
    reference mask is invalid.
    """
    valid, reason = validate_reference_mask(reference_mask)
    if not valid:
        raise ValueError(f"Invalid reference mask: {reason}")
    return compute_iou(disc_baseline_mask(reference_mask), reference_mask)


def compute_iou_for_heatmap(heatmap, reference_mask, thresholds=(PRIMARY_THRESHOLD, 0.3, 0.7)):
    """IoU at the primary threshold and at sensitivity thresholds.

    Returns a dict with keys iou_0.5, iou_0.3, iou_0.7, plus the
    attribution area and reference area as fractions of the image,
    the centred-disc baseline IoU, and the full-image baseline.
    Raises ValueError if the reference mask is invalid.
    """
    valid, reason = validate_reference_mask(reference_mask)
    if not valid:
        raise ValueError(f"Invalid reference mask: {reason}")
    flat_ref = _to_binary_list(reference_mask)
    n = len(flat_ref)
    out = {}
    for t in thresholds:
        mask = heatmap_to_mask(heatmap, threshold=float(t))
        key = f"iou_{t:.1f}"
        out[key] = compute_iou(mask, reference_mask)
        out[f"attribution_area_{t:.1f}"] = sum(_to_binary_list(mask)) / n if n else 0.0
    out["reference_area"] = sum(flat_ref) / n if n else 0.0
    out["disc_baseline_iou"] = disc_baseline_iou(reference_mask)
    out["full_image_baseline"] = out["reference_area"]
    return out


def evaluate_cohort(per_image):
    """Summarise per-image IoU rows into a cohort summary.

    per_image is a list of dicts, each with at least:
    image_id, true_class, pred_class, correct, iou_0.5, iou_0.3, iou_0.7.
    Optional: model, reference_area, disc_baseline_iou.

    Returns a dict with: n, coverage note, overall mean IoU at each
    threshold, per-class mean IoU, class-balanced mean IoU, mean IoU
    for correct predictions, mean IoU for incorrect predictions, the
    full-image-mask baseline mean (lesion area fraction), and the mean
    centred-disc baseline IoU. Report the disc baseline next to every
    CAM IoU.
    """
    rows = [r for r in per_image if r.get("iou_0.5") is not None]
    if not rows:
        return {
            "n": 0,
            "overall_mean_iou_0.5": 0.0,
            "overall_mean_iou_0.3": 0.0,
            "overall_mean_iou_0.7": 0.0,
            "per_class_mean_iou_0.5": {},
            "class_balanced_mean_iou_0.5": 0.0,
            "correct_mean_iou_0.5": 0.0,
            "incorrect_mean_iou_0.5": 0.0,
            "full_image_baseline_mean": 0.0,
            "disc_baseline_mean_iou": 0.0,
            "note": "No valid annotated images in this cohort.",
        }

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    per_class = {}
    for row in rows:
        per_class.setdefault(str(row.get("true_class", "unknown")), []).append(float(row["iou_0.5"]))
    per_class_mean = {k: mean(v) for k, v in per_class.items()}
    correct = [float(r["iou_0.5"]) for r in rows if r.get("correct")]
    incorrect = [float(r["iou_0.5"]) for r in rows if not r.get("correct")]
    baselines = [float(r["reference_area"]) for r in rows if r.get("reference_area") is not None]
    disc = [float(r["disc_baseline_iou"]) for r in rows if r.get("disc_baseline_iou") is not None]
    return {
        "n": len(rows),
        "overall_mean_iou_0.5": mean([float(r["iou_0.5"]) for r in rows]),
        "overall_mean_iou_0.3": mean([float(r["iou_0.3"]) for r in rows]),
        "overall_mean_iou_0.7": mean([float(r["iou_0.7"]) for r in rows]),
        "per_class_mean_iou_0.5": per_class_mean,
        "class_balanced_mean_iou_0.5": mean(list(per_class_mean.values())) if per_class_mean else 0.0,
        "correct_mean_iou_0.5": mean(correct),
        "incorrect_mean_iou_0.5": mean(incorrect),
        "n_correct": len(correct),
        "n_incorrect": len(incorrect),
        "full_image_baseline_mean": mean(baselines) if baselines else 0.0,
        "disc_baseline_mean_iou": mean(disc) if disc else 0.0,
        "note": "IoU measures overlap only. It does not prove the model is right.",
    }
