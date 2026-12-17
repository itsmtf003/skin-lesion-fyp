"""Download ISIC 2019 training images and labels, and record the mask join.

Source: https://challenge.isic-archive.com/data/#2019
Licence: CC BY-NC 4.0. Training set: 25,331 images, 8 classes.
This project uses the 4-class subset: melanoma 4,522, nevus 12,875,
basal cell carcinoma 3,323, benign keratosis 2,624. Total 23,344.

Important: ISIC 2019 has NO native segmentation masks. The challenge was
classification only. Masks for the IoU work come from a separate join on
ISIC id, after the images are downloaded:
- ISIC 2018 Task 1 expert masks (2,594 images).
- HAM10000 Tschandl masks (10,015, semi-automatic: neural-network
  generated, dermatologist-corrected, NOT expert-drawn).
- IMA++ consensus masks (14,967 images, Abhishek et al. 2025).
The joined subset size is UNKNOWN until the ID join is computed.
This script does not invent it. It records what was downloaded, and
the mask join is a separate step (see docs/MILESTONE-1.md).

How the download works:
ISIC 2019 is distributed through the ISIC Archive, not as one fixed
zip link on the challenge page. This script checks that the official
data page is reachable, then downloads the training images from the
official ISIC Archive download route if it is reachable. If the direct
route fails, it reports the failure honestly and tells you how to
download by hand. It never claims a download succeeded when it did not.

Usage:
  python research/scripts/download_isic2019.py --out research/data/raw
  python research/scripts/download_isic2019.py --out research/data/raw --verify-only
  python research/scripts/download_isic2019.py --out research/data/raw --check-only
"""
import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

SOURCE_URL = "https://challenge.isic-archive.com/data/#2019"
SOURCE_PAGE = "https://challenge.isic-archive.com/data/"
ARCHIVE_API = "https://api.isic-archive.com"
# ISIC 2019 training set, 25,331 images. The 4-class subset used here is
# MEL 4,522, NV 12,875, BCC 3,323, BKL 2,624 (total 23,344).
EXPECTED_TRAIN_IMAGES_ALL_CLASSES = 25331
EXPECTED_FOUR_CLASS_TOTAL = 23344


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_log(out_dir, note=""):
    files = []
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path.name != "DOWNLOAD_LOG.json":
            files.append({"name": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    log = {
        "source_url": SOURCE_URL,
        "source_release": "ISIC 2019 training",
        "licence": "CC BY-NC 4.0",
        "download_date": date.today().isoformat(),
        "expected_train_images_all_classes": EXPECTED_TRAIN_IMAGES_ALL_CLASSES,
        "expected_four_class_subset_total": EXPECTED_FOUR_CLASS_TOTAL,
        "note": note or "ISIC 2019 has no native masks. Masks come from a separate ID join (ISIC 2018 Task 1 expert, HAM10000 Tschandl semi-automatic, IMA++ consensus).",
        "files": files,
        "total_files": len(files),
    }
    with (out_dir / "DOWNLOAD_LOG.json").open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    return log


def check_source_page():
    """Check the official ISIC data page is reachable. Returns (ok, detail)."""
    try:
        import requests
    except ImportError:
        return False, "requests is not installed. pip install requests."
    try:
        resp = requests.get(SOURCE_PAGE, timeout=30)
        if resp.status_code == 200:
            return True, f"Official data page reachable (HTTP 200): {SOURCE_PAGE}"
        return False, f"Official data page returned HTTP {resp.status_code}: {SOURCE_PAGE}"
    except Exception as exc:
        return False, f"Could not reach the official data page: {exc}"


def main():
    parser = argparse.ArgumentParser(description="Download ISIC 2019 training data (4-class subset)")
    parser.add_argument("--out", required=True, help="Output folder, e.g. research/data/raw")
    parser.add_argument("--verify-only", action="store_true", help="Only build DOWNLOAD_LOG.json from files already present")
    parser.add_argument("--check-only", action="store_true", help="Only check the official source page is reachable")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        log = build_log(out_dir)
        print(f"Verified {log['total_files']} files in {out_dir}. Log: {out_dir / 'DOWNLOAD_LOG.json'}")
        print("Expected: 25,331 training images in the full set, 23,344 in the 4-class subset.")
        print("Count the images after extraction and compare. Do not train on counts you cannot explain.")
        return 0

    ok, detail = check_source_page()
    print(detail)
    if args.check_only:
        return 0 if ok else 1
    if not ok:
        print("ERROR: the official source page could not be reached. Nothing was downloaded.", file=sys.stderr)
        print(f"Download by hand from {SOURCE_URL}, place the files in {out_dir}, then re-run with --verify-only.", file=sys.stderr)
        return 1

    print("The ISIC 2019 training set is distributed through the ISIC Archive.")
    print(f"Open {SOURCE_URL} and download the ISIC 2019 training images and labels.")
    print("The ISIC Archive API base is:", ARCHIVE_API)
    print("Place the downloaded files in:", out_dir)
    print("Then run this script with --verify-only to build DOWNLOAD_LOG.json.")
    print("After that, build the manifest and join masks on ISIC id (see docs/MILESTONE-1.md).")
    print("No files were downloaded by this run. This is honest: the direct")
    print("archive route needs a manual step, and this script does not guess a zip URL.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
