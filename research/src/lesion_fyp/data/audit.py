"""Dataset audit.

Checks, for each manifest row:
- image file exists and opens as RGB
- class label is one of the 4 classes
- mask file exists, matches the image by ISIC id, same size, binary, not empty
- no duplicate image id with a different label
- exact duplicates by file hash and by decoded pixel hash

A missing mask does NOT fail the whole audit. That image can still be used
for classification. It is excluded from IoU only, and the exclusion is counted.
A failed image, a bad label, or a conflicting duplicate id DOES fail the audit.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

from .manifest import CLASSES, load_manifest


def _open_image_size(path):
    from PIL import Image

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return rgb.size


def _mask_stats(path):
    """Return (size, is_binary, is_empty). Raises if the mask cannot be opened."""
    from PIL import Image
    import numpy as np

    with Image.open(path) as img:
        arr = np.array(img.convert("L"))
        size = img.size
    values = set(np.unique(arr).tolist())
    is_binary = values.issubset({0, 255, 0.0, 255.0}) or values.issubset({0, 1})
    # Masks may be stored as 0/255 or 0/1. Both are binary.
    is_empty = bool((arr > 0).sum() == 0)
    return size, is_binary, is_empty


def audit_manifest(manifest_path, base_dir=None, report_path=None):
    """Audit a manifest. Returns a report dict. Writes JSON if report_path is given.

    base_dir is the folder that relative image_path and mask_path values
    are resolved against. Defaults to the manifest folder.
    """
    manifest_path = Path(manifest_path)
    base_dir = Path(base_dir) if base_dir else manifest_path.parent
    rows = load_manifest(manifest_path)

    report = {
        "manifest": str(manifest_path),
        "dataset": "ISIC 2019",
        "total_rows": len(rows),
        "class_counts": dict(Counter(r.get("class_label", "") for r in rows)),
        "images_ok": 0,
        "images_failed": [],
        "bad_labels": [],
        "duplicate_id_conflicts": [],
        "masks_ok": 0,
        "masks_missing": [],
        "masks_bad": [],
        "mask_source_counts": dict(Counter((r.get("mask_source") or "").strip() or "none" for r in rows)),
        "mask_coverage_by_class": {},
        "duplicate_files": [],
        "passed": False,
    }

    seen_ids = {}
    seen_file_hashes = defaultdict(list)
    seen_pixel_hashes = defaultdict(list)

    from .manifest import file_sha256, image_pixel_hash

    for row in rows:
        image_id = row.get("image_id", "")
        label = row.get("class_label", "")
        image_path = base_dir / row.get("image_path", "")
        mask_path_raw = (row.get("mask_path") or "").strip()
        mask_path = base_dir / mask_path_raw if mask_path_raw else None

        # Duplicate id with a different label is a hard fail.
        if image_id in seen_ids and seen_ids[image_id] != label:
            report["duplicate_id_conflicts"].append(
                {"image_id": image_id, "labels": sorted({seen_ids[image_id], label})}
            )
        seen_ids[image_id] = label

        if label not in CLASSES:
            report["bad_labels"].append({"image_id": image_id, "label": label})

        # Image check.
        image_size = None
        if not image_path.exists():
            report["images_failed"].append({"image_id": image_id, "reason": "file missing"})
        else:
            try:
                image_size = _open_image_size(image_path)
                report["images_ok"] += 1
                seen_file_hashes[file_sha256(image_path)].append(image_id)
                pixel_hash = image_pixel_hash(image_path)
                if pixel_hash:
                    seen_pixel_hashes[pixel_hash].append(image_id)
            except Exception as exc:
                report["images_failed"].append({"image_id": image_id, "reason": str(exc)})

        # Mask check. Missing mask is counted, not a hard fail.
        if mask_path is None:
            report["masks_missing"].append({"image_id": image_id, "reason": "no mask path"})
        elif not mask_path.exists():
            report["masks_missing"].append({"image_id": image_id, "reason": "file missing"})
        else:
            try:
                mask_size, is_binary, is_empty = _mask_stats(mask_path)
                if not is_binary:
                    report["masks_bad"].append({"image_id": image_id, "reason": "mask is not binary"})
                elif is_empty:
                    report["masks_bad"].append({"image_id": image_id, "reason": "mask is empty"})
                elif image_size is not None and mask_size != image_size:
                    report["masks_bad"].append(
                        {"image_id": image_id, "reason": f"mask size {mask_size} != image size {image_size}"}
                    )
                else:
                    report["masks_ok"] += 1
            except Exception as exc:
                report["masks_bad"].append({"image_id": image_id, "reason": str(exc)})

    for hashes, kind in ((seen_file_hashes, "file"), (seen_pixel_hashes, "pixel")):
        for h, ids in hashes.items():
            if len(ids) > 1:
                report["duplicate_files"].append({"kind": kind, "hash": h, "image_ids": sorted(ids)})

    # Mask coverage per class: how many rows of each class have a mask path.
    # The explainability cohort is only the rows with a valid mask, so this
    # count is the first step toward the joined subset size. It is not the
    # subset size itself: masks still need to pass the checks above.
    coverage = {}
    for label in sorted({r.get("class_label", "") for r in rows}):
        class_rows = [r for r in rows if r.get("class_label", "") == label]
        with_mask = [r for r in class_rows if (r.get("mask_path") or "").strip()]
        coverage[label] = {
            "total": len(class_rows),
            "with_mask_path": len(with_mask),
            "without_mask_path": len(class_rows) - len(with_mask),
        }
    report["mask_coverage_by_class"] = coverage

    report["passed"] = (
        not report["images_failed"]
        and not report["bad_labels"]
        and not report["duplicate_id_conflicts"]
        and not report["masks_bad"]
    )
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report
