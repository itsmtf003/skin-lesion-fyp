"""Save Grad-CAM overlay pictures.

One picture has 3 panels, side by side:
1. Original image.
2. Original image with the heatmap on top (red is high attention).
3. Binary attribution mask (white is where the heatmap is at or above
   the threshold) with the true lesion outline in green, if given.

Uses matplotlib and PIL only. No text in the picture claims a result
is real unless the caller passes real labels. The title is plain text
passed in by the caller.
"""
from pathlib import Path

import numpy as np
from PIL import Image


def _to_pil_image(image):
    """Accept a PIL image, a file path, or a numpy array. Return a PIL image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        return Image.fromarray(arr.astype("uint8"), mode="L").convert("RGB")
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        if arr.max() <= 1.0:
            arr = (arr * 255).astype("uint8")
        return Image.fromarray(arr.astype("uint8")).convert("RGB")
    raise ValueError(f"Cannot turn image of shape {arr.shape} into a picture")


def _heatmap_overlay(original_pil, heatmap):
    """Blend a heatmap onto the original image. Returns a PIL image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heat = np.asarray(heatmap, dtype=float)
    heat = np.clip(heat, 0.0, 1.0)
    cmap = plt.get_cmap("jet")
    coloured = (cmap(heat)[:, :, :3] * 255).astype("uint8")
    coloured_pil = Image.fromarray(coloured).resize(original_pil.size, Image.BILINEAR)
    base = np.asarray(original_pil).astype(float)
    over = np.asarray(coloured_pil).astype(float)
    blended = (0.55 * base + 0.45 * over).astype("uint8")
    return Image.fromarray(blended)


def save_overlay(original_image, heatmap, mask, out_path, title="", model_name="", predicted_class="", iou=None, reference_mask=None):
    """Save a 3-panel overlay picture.

    Args:
        original_image: PIL image, path, or numpy array.
        heatmap: 224 x 224 array, values 0 to 1.
        mask: binary attribution mask, same shape as the heatmap.
        out_path: where to save the PNG.
        title, model_name, predicted_class: plain text for the title.
        iou: float or None. Shown in the title if given.
        reference_mask: optional binary mask, drawn as a green outline
            on the third panel.
    Returns the output path as a string.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    original_pil = _to_pil_image(original_image)
    heat = np.asarray(heatmap, dtype=float)
    mask_arr = np.asarray(mask)
    overlay = _heatmap_overlay(original_pil, heat)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original_pil)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title("Grad-CAM heatmap")
    axes[1].axis("off")
    axes[2].imshow(mask_arr, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Attribution mask (threshold 0.5)")
    axes[2].axis("off")
    if reference_mask is not None:
        ref = np.asarray(reference_mask)
        axes[2].contour(ref, levels=[0.5], colors="lime", linewidths=1.5)
        axes[2].set_title("Attribution mask + true outline (green)")
    label = title or "Grad-CAM"
    if model_name:
        label += f" | {model_name}"
    if predicted_class:
        label += f" | predicted: {predicted_class}"
    if iou is not None:
        label += f" | IoU 0.5: {float(iou):.3f}"
    fig.suptitle(label, fontsize=11)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def save_heatmap_only(heatmap, out_path):
    """Save just the heatmap as a PNG. Returns the output path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heat = np.asarray(heatmap, dtype=float)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(out, heat, cmap="jet", vmin=0, vmax=1)
    return str(out)
