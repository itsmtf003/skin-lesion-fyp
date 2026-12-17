"""Manifest handling.

A manifest is one CSV row per image. Columns are fixed in
research/data/manifest_template.csv and in research/configs/data.yaml.
Never build a patient id from age or sex. Use null when an id is missing.
"""
import csv
import hashlib
from pathlib import Path

REQUIRED_COLUMNS = [
    "image_id",
    "image_path",
    "class_label",
    "mask_path",
    "mask_source",
    "patient_id",
    "lesion_id",
    "source_release",
    "image_hash",
    "group_id",
    "split",
]

# mask_source values. Empty means the image has no mask.
# Tschandl masks are semi-automatic (neural-network generated,
# dermatologist-corrected), NOT expert-drawn. Say so wherever masks are reported.
MASK_SOURCES = [
    "isic2018_task1_expert",
    "ham10000_tschandl_semi_auto",
    "ima_plus_plus_consensus",
]

CLASSES = ["melanoma", "nevus", "basal_cell_carcinoma", "benign_keratosis"]


def load_manifest(path):
    """Load a manifest CSV as a list of dicts. Raises if the file is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    validate_manifest_columns(rows, path)
    return rows


def validate_manifest_columns(rows, path="manifest"):
    """Check the header has every required column. Returns True if ok."""
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"Manifest {path} is missing columns: {missing}")
    return True


def file_sha256(path):
    """SHA256 hash of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_pixel_hash(path):
    """Hash of decoded RGB pixels. Catches exact duplicates with different file names.

    Returns None if the image cannot be opened. Callers must report that case,
    not silently skip it.
    """
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required for pixel hashing. pip install Pillow") from exc
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return hashlib.sha256(rgb.tobytes()).hexdigest()
    except Exception:
        return None
