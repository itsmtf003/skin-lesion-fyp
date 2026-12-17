"""Cohort runner for Milestone 3: Grad-CAM, Grad-CAM++, EigenCAM + IoU.

Run it from research/ with the CLI:
  python -m lesion_fyp.cli explain --manifest data/split_manifest.csv --model hybrid_efficientnet_vit --run artifacts/runs/E03-hybrid-seed42 --out artifacts/explain/E03-hybrid-seed42

Rules:
- All three XAI methods run on the SAME annotated cohort, with the SAME
  threshold policy (0.5 primary, 0.3 and 0.7 sensitivity), so the
  comparison is fair. No method gets a different set of images.
- The same annotated cohort is used for all 3 models. Only test-split
  rows with a valid, non-empty reference mask are included.
- Invalid or empty masks are excluded, with counts and reasons.
- The primary target class is the predicted class. Results are grouped
  by true diagnosis, with correct and incorrect predictions separate.
- Every CAM IoU is reported next to the centred-disc baseline: a fixed
  disc centred on the image, covering the same area as the reference mask.
- Outputs: per-image CSV (one row per image, IoU columns per method),
  summary JSON (per-method summaries plus the disc baseline), and a
  failure gallery list (lowest IoU 10, highest IoU 10, per method).
- If torch, the checkpoint, the manifest, or a mask is missing, this
  fails with a clear message. It never invents a result.
"""
import csv
import json
from pathlib import Path

from .interface import XAI_METHODS

CLASSES = ["melanoma", "nevus", "basal_cell_carcinoma", "benign_keratosis"]
MODEL_BUILDERS = {
    "efficientnet_b0": "efficientnet_b0",
    "vit_small": "vit_small",
    "hybrid_efficientnet_vit": "hybrid_efficientnet_vit",
}

# method name -> predict-and-explain function from the method module.
METHOD_FUNCTIONS = {
    "gradcam": "predict_and_explain",
    "gradcam_plus": "predict_and_explain_plus",
    "eigencam": "predict_and_explain_eigencam",
}


def _load_image_and_mask(image_path, mask_path):
    from PIL import Image

    import numpy as np

    from ..data.transforms import get_eval_transforms, resize_mask_pil

    with Image.open(image_path) as img:
        tensor = get_eval_transforms()(img.convert("RGB"))
        original = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    with Image.open(mask_path) as m:
        mask_pil = resize_mask_pil(m.convert("L"))
        mask = (np.asarray(mask_pil) > 127).astype(int)
    return tensor, original, mask


def _method_predict_functions(methods):
    """Resolve method names to their predict-and-explain functions."""
    from .eigencam import predict_and_explain_eigencam
    from .gradcam import predict_and_explain
    from .gradcam_plus import predict_and_explain_plus

    available = {
        "gradcam": predict_and_explain,
        "gradcam_plus": predict_and_explain_plus,
        "eigencam": predict_and_explain_eigencam,
    }
    out = {}
    for method in methods:
        if method not in available:
            raise ValueError(f"Unknown XAI method {method!r}. Use one of {list(available)}.")
        out[method] = available[method]
    return out


def evaluate_cohort_run(manifest_path, model_name, run_dir, out_dir, split="test", device="cpu", limit=None, methods=None):
    """Run all three XAI methods + IoU for one model on the annotated test cohort.

    Args:
        manifest_path: frozen split manifest CSV.
        model_name: efficientnet_b0, vit_small, or hybrid_efficientnet_vit.
        run_dir: folder with config.json and best.pt.
        out_dir: folder for per-image CSV, summary JSON, overlays.
        split: split to use, default "test".
        device: "cpu" or "cuda".
        limit: max images to run, or None for all.
        methods: tuple of method names, default all three
            ("gradcam", "gradcam_plus", "eigencam").

    Returns the summary dict. Raises FileNotFoundError with a clear
    message if the manifest, checkpoint, or data is missing.
    """
    methods = tuple(methods) if methods else XAI_METHODS
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {model_name!r}. Use efficientnet_b0, vit_small, or hybrid_efficientnet_vit.")
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run audit then split first (Milestone 1).")
    run_dir = Path(run_dir)
    if not (run_dir / "best.pt").exists():
        raise FileNotFoundError(f"No checkpoint best.pt in {run_dir}. Train the model first (Milestone 2).")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    for method in methods:
        (out_dir / "overlays" / method).mkdir(parents=True, exist_ok=True)

    import torch  # noqa: F401  (needed by the model and XAI code below)

    from ..data.manifest import load_manifest
    from ..inference import load_model_bundle
    from .iou import compute_iou_for_heatmap, evaluate_cohort, heatmap_to_mask, validate_reference_mask
    from .visualize import save_overlay

    explain_fns = _method_predict_functions(methods)

    rows = [r for r in load_manifest(manifest_path) if r.get("split") == split]
    if limit:
        rows = rows[: int(limit)]
    model, bundle_info = load_model_bundle(run_dir, device=device)
    base_dir = manifest_path.parent

    per_image = []
    excluded = []
    failed = []
    for row in rows:
        image_id = row.get("image_id", "")
        mask_rel = row.get("mask_path", "")
        if not mask_rel:
            excluded.append({"image_id": image_id, "reason": "no mask path in manifest"})
            continue
        image_path = base_dir / row["image_path"]
        mask_path = base_dir / mask_rel
        if not image_path.exists():
            excluded.append({"image_id": image_id, "reason": f"image missing: {image_path}"})
            continue
        if not mask_path.exists():
            excluded.append({"image_id": image_id, "reason": f"mask missing: {mask_path}"})
            continue
        tensor, original, mask = _load_image_and_mask(image_path, mask_path)
        valid, reason = validate_reference_mask(mask)
        if not valid:
            excluded.append({"image_id": image_id, "reason": reason})
            continue
        # One prediction, shared by all three methods. The predicted class
        # is the target class for Grad-CAM and Grad-CAM++. EigenCAM is
        # class-independent and ignores it.
        first_method = methods[0]
        first = explain_fns[first_method](model, tensor)
        true_label = row["class_label"]
        true_idx = CLASSES.index(true_label)
        pred_idx = first["predicted_index"]
        pred_label = CLASSES[pred_idx]
        record = {
            "image_id": image_id,
            "model": model_name,
            "true_class": true_label,
            "pred_class": pred_label,
            "correct": bool(true_idx == pred_idx),
        }
        heatmaps = {first_method: first["heatmap"]}
        for method in methods[1:]:
            try:
                heatmaps[method] = explain_fns[method](model, tensor)["heatmap"]
            except (RuntimeError, ValueError) as exc:
                failed.append({"image_id": image_id, "method": method, "reason": str(exc)})
                heatmaps[method] = None
        disc_iou = None
        for method in methods:
            heatmap = heatmaps[method]
            if heatmap is None:
                record[f"{method}_iou_0.5"] = None
                record[f"{method}_iou_0.3"] = None
                record[f"{method}_iou_0.7"] = None
                continue
            ious = compute_iou_for_heatmap(heatmap, mask)
            if disc_iou is None:
                disc_iou = round(float(ious["disc_baseline_iou"]), 4)
            record[f"{method}_iou_0.5"] = round(float(ious["iou_0.5"]), 4)
            record[f"{method}_iou_0.3"] = round(float(ious["iou_0.3"]), 4)
            record[f"{method}_iou_0.7"] = round(float(ious["iou_0.7"]), 4)
            if method == "gradcam":
                record["reference_area"] = round(float(ious["reference_area"]), 4)
                attribution = heatmap_to_mask(heatmap, threshold=0.5)
                overlay_path = save_overlay(
                    original, heatmap, attribution, out_dir / "overlays" / "gradcam" / f"{image_id}.png",
                    title=f"{image_id}", model_name=model_name, predicted_class=pred_label,
                    iou=ious["iou_0.5"], reference_mask=mask,
                )
                record["overlay"] = overlay_path
        record["disc_baseline_iou"] = disc_iou
        # Backwards-compatible keys: iou_0.5 etc. mean Grad-CAM, as before.
        record["iou_0.5"] = record.get("gradcam_iou_0.5")
        record["iou_0.3"] = record.get("gradcam_iou_0.3")
        record["iou_0.7"] = record.get("gradcam_iou_0.7")
        per_image.append(record)

    # Per-method summaries, each on the same cohort. The evaluate_cohort
    # helper expects iou_0.5 keys, so build a renamed view per method.
    per_method = {}
    for method in methods:
        view = []
        for r in per_image:
            row = dict(r)
            row["iou_0.5"] = r.get(f"{method}_iou_0.5")
            row["iou_0.3"] = r.get(f"{method}_iou_0.3")
            row["iou_0.7"] = r.get(f"{method}_iou_0.7")
            view.append(row)
        per_method[method] = evaluate_cohort(view)

    summary = {
        "model": model_name,
        "run_dir": str(run_dir),
        "split": split,
        "methods": list(methods),
        "n_total_rows": len(rows),
        "n": len(per_image),
        "n_excluded": len(excluded),
        "excluded": excluded,
        "excluded_reasons": {},
        "n_failed_method_runs": len(failed),
        "failed_method_runs": failed,
        "per_method": per_method,
        # Backwards-compatible top-level keys: Grad-CAM summary, as before.
        "overall_mean_iou_0.5": per_method["gradcam"]["overall_mean_iou_0.5"] if "gradcam" in per_method else 0.0,
        "per_class_mean_iou_0.5": per_method["gradcam"]["per_class_mean_iou_0.5"] if "gradcam" in per_method else {},
        "disc_baseline_mean_iou": per_method["gradcam"]["disc_baseline_mean_iou"] if "gradcam" in per_method else 0.0,
    }
    for item in excluded:
        summary["excluded_reasons"][item["reason"]] = summary["excluded_reasons"].get(item["reason"], 0) + 1
    # Failure gallery per method, on Grad-CAM IoU for the top-level list.
    by_iou = sorted(per_image, key=lambda r: (r["iou_0.5"] is None, r["iou_0.5"] if r["iou_0.5"] is not None else 0.0))
    summary["lowest_iou_10"] = [r["image_id"] for r in by_iou[:10]]
    summary["highest_iou_10"] = [r["image_id"] for r in by_iou[-10:]][::-1]
    summary["failure_gallery"] = {
        "lowest_iou_10": [{"image_id": r["image_id"], "true_class": r["true_class"], "pred_class": r["pred_class"], "iou_0.5": r["iou_0.5"], "overlay": r.get("overlay", "")} for r in by_iou[:10]],
        "highest_iou_10": [{"image_id": r["image_id"], "true_class": r["true_class"], "pred_class": r["pred_class"], "iou_0.5": r["iou_0.5"], "overlay": r.get("overlay", "")} for r in by_iou[-10:]][::-1],
    }

    csv_path = out_dir / "per_image_iou.csv"
    fieldnames = ["image_id", "model", "true_class", "pred_class", "correct"]
    for method in methods:
        fieldnames += [f"{method}_iou_0.5", f"{method}_iou_0.3", f"{method}_iou_0.7"]
    fieldnames += ["disc_baseline_iou", "reference_area", "overlay"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in per_image:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
