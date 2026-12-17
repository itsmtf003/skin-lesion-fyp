"""Build research/data/manifest.csv for the skin-lesion FYP.

Joins, on ISIC id:
- ISIC 2019 training ground truth (4-class subset: MEL, NV, BCC, BKL)
- ISIC 2019 training metadata (lesion_id; patient_id is NOT in any source,
  so it stays empty - never invent one)
- Mask sources, one mask per image, priority order:
    1. isic2018_task1_expert  (ISIC 2018 Task 1 expert masks, 2,594)
    2. ima_plus_plus_consensus (IMA++ consensus: majority vote first, then
       STAPLE; single-annotation image uses its one annotation)
    3. ham10000_tschandl_semi_auto (Tschandl masks: neural-network
       generated, dermatologist-corrected, NOT expert-drawn)
  The priority is a project decision, recorded here and in the data card.
  An image with no mask from any source keeps empty mask fields; it is
  still usable for classification and is excluded from IoU only.

The joined subset size is computed by this script and written to the
join report. It is never guessed.

Duplicate files: the same image is published under several ISIC ids,
sometimes with different lesion ids and even different labels. Rows that
share a file hash are merged into one group_id (``dup-<hash>``) so the
split keeps them together; see merge_duplicate_groups().

Layout (relative to research/data):
  raw/images/<ISIC id>.jpg                 extracted ISIC 2019 training images
  raw/masks/isic2018_task1/...              extracted ISIC 2018 Task 1 GT zip
  raw/masks/ham10000_tschandl/...          extracted Tschandl segmentations zip
  raw/masks/ima_plus_plus/...              extracted IMA++ segs.zip
  raw/ima_plus_plus_seg_metadata.csv       IMA++ segmentation metadata

Usage:
  python research/scripts/build_manifest.py
  python research/scripts/build_manifest.py --data research/data --out research/data/manifest.csv
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

CLASSES_4 = {
    "MEL": "melanoma",
    "NV": "nevus",
    "BCC": "basal_cell_carcinoma",
    "BKL": "benign_keratosis",
}
GT_COLUMNS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]

MANIFEST_COLUMNS = [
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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def index_masks_by_id(files, suffix="_segmentation.png"):
    """Map ISIC id -> relative mask path for files named <id>_segmentation.png.

    Skips AppleDouble sidecar files (``._*.png``), which are macOS metadata,
    not masks.
    """
    index = {}
    for path in files:
        name = path.name
        if name.startswith("._"):
            continue
        if not name.endswith(suffix):
            continue
        image_id = name[: -len(suffix)]
        index[image_id] = path
    return index


def merge_duplicate_groups(rows):
    """Merge rows that are the same lesion or the same file into one group.

    Rows are unioned when they share a lesion_id or an image_hash, then each
    connected component gets one group_id. A component with exactly one
    lesion_id keeps that lesion_id as its group_id. A component with several
    lesion_ids (or none) gets ``dup-<first 12 hex of its smallest image
    hash>``. This matters because ISIC publishes the same file under
    several ids, sometimes with different lesion ids and even different
    labels, so lesion grouping alone puts one image in two splits at once.

    Returns (duplicate_components, duplicate_rows, merged_lesion_components,
    label_conflict_components): duplicate components are the ones joined by
    a shared file hash; merged_lesion components are the ones that join
    more than one lesion_id; label conflicts are duplicate components whose
    rows disagree on class_label.
    """
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    by_lesion = {}
    by_hash = {}
    for i, r in enumerate(rows):
        lesion = (r.get("lesion_id") or "").strip()
        if lesion:
            if lesion in by_lesion:
                union(i, by_lesion[lesion])
            else:
                by_lesion[lesion] = i
        image_hash = (r.get("image_hash") or "").strip()
        if image_hash:
            if image_hash in by_hash:
                union(i, by_hash[image_hash])
            else:
                by_hash[image_hash] = i

    components = {}
    for i in range(len(rows)):
        components.setdefault(find(i), []).append(i)

    duplicate_components = 0
    duplicate_rows = 0
    merged_lesion_components = 0
    label_conflict_components = 0
    for members in components.values():
        if len(members) == 1:
            continue
        lesions = {rows[i]["lesion_id"] for i in members if rows[i]["lesion_id"]}
        hashes = sorted({rows[i]["image_hash"] for i in members if rows[i]["image_hash"]})
        hash_counts = Counter(rows[i]["image_hash"] for i in members if rows[i]["image_hash"])
        is_duplicate = any(c > 1 for c in hash_counts.values())
        if len(lesions) == 1:
            group_id = next(iter(lesions))
        else:
            group_id = "dup-" + (hashes[0][:12] if hashes else "noid")
            if len(lesions) > 1:
                merged_lesion_components += 1
        if is_duplicate:
            duplicate_components += 1
            duplicate_rows += len(members)
            if len({rows[i]["class_label"] for i in members}) > 1:
                label_conflict_components += 1
        for i in members:
            rows[i]["group_id"] = group_id
    return duplicate_components, duplicate_rows, merged_lesion_components, label_conflict_components


def load_ima_index(masks_root, metadata_csv):
    """Map ISIC id -> (relative mask path, kind).

    Kind is one of: 'mv' (majority-vote consensus), 'st' (STAPLE consensus),
    'single' (the image's only annotation).
    Preference: MV consensus, then STAPLE consensus, then single annotation.
    Images with several human annotations but no consensus row are left
    without an IMA++ mask (never pick one annotator arbitrarily).
    """
    seg_files = {}
    for path in masks_root.rglob("*.png"):
        seg_files[path.name] = path
    chosen = {}
    with open(metadata_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_image = {}
    for row in rows:
        by_image.setdefault(row["ISIC_id"], []).append(row)
    for image_id, rs in by_image.items():
        mv = [r for r in rs if r["seg_filename"].endswith("_MV_MV_MV_MV.png")]
        st = [r for r in rs if r["seg_filename"].endswith("_ST_ST_ST_ST.png")]
        if mv:
            pick, kind = mv[0], "mv"
        elif st:
            pick, kind = st[0], "st"
        elif len(rs) == 1:
            pick, kind = rs[0], "single"
        else:
            continue
        path = seg_files.get(pick["seg_filename"])
        if path is None:
            continue
        chosen[image_id] = (path, kind)
    return chosen, len(rows), len(by_image)


def main():
    parser = argparse.ArgumentParser(description="Build the FYP manifest with joined masks")
    parser.add_argument("--data", default="research/data", help="Data folder (contains raw/)")
    parser.add_argument("--out", default=None, help="Output manifest CSV (default: <data>/manifest.csv)")
    parser.add_argument("--report", default=None, help="Join report JSON (default: <data>/mask_join_report.json)")
    args = parser.parse_args()
    data_dir = Path(args.data)
    raw = data_dir / "raw"
    out_path = Path(args.out) if args.out else data_dir / "manifest.csv"
    report_path = Path(args.report) if args.report else data_dir / "mask_join_report.json"

    # --- Classification cohort: ISIC 2019 ground truth, 4 classes only ---
    gt_path = raw / "ISIC_2019_Training_GroundTruth.csv"
    labels = {}
    with open(gt_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            values = {c: float(row[c]) for c in GT_COLUMNS}
            top = max(values, key=values.get)
            if values[top] != 1.0 or sum(1 for v in values.values() if v == 1.0) != 1:
                raise ValueError(f"Ground truth row is not one-hot: {row}")
            if top in CLASSES_4:
                labels[row["image"]] = CLASSES_4[top]
    print(f"ISIC 2019 4-class subset: {len(labels)} images {dict(Counter(labels.values()))}")

    # --- Lesion ids from ISIC 2019 metadata (patient_id does not exist) ---
    meta_path = raw / "ISIC_2019_Training_Metadata.csv"
    lesion_ids = {}
    with open(meta_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lesion_ids[row["image"]] = (row.get("lesion_id") or "").strip()
    n_missing_lesion = sum(1 for i in labels if not lesion_ids.get(i))
    print(f"Rows without lesion_id in the 4-class subset: {n_missing_lesion} "
          f"(these fall back to image_id grouping in the split; see data card)")

    # --- Mask indexes ---
    expert = index_masks_by_id((raw / "masks" / "isic2018_task1").rglob("*_segmentation.png"))
    tschandl = index_masks_by_id((raw / "masks" / "ham10000_tschandl").rglob("*.png"))
    ima, ima_meta_rows, ima_images = load_ima_index(
        raw / "masks" / "ima_plus_plus", raw / "ima_plus_plus_seg_metadata.csv"
    )
    print(f"Mask sources indexed: expert={len(expert)}, ima_consensus={len(ima)} "
          f"(from {ima_meta_rows} metadata rows, {ima_images} images), tschandl={len(tschandl)}")

    # --- Join: one mask per image, priority expert > IMA++ consensus > Tschandl ---
    images_dir = raw / "images"
    rows = []
    stats = Counter()
    per_class_mask = {c: Counter() for c in CLASSES_4.values()}
    for image_id in sorted(labels):
        image_file = images_dir / f"{image_id}.jpg"
        if not image_file.exists():
            raise FileNotFoundError(f"Image file missing: {image_file}")
        mask_path, mask_source = "", ""
        if image_id in expert:
            mask_path = expert[image_id].relative_to(data_dir).as_posix()
            mask_source = "isic2018_task1_expert"
        elif image_id in ima:
            mask_path = ima[image_id][0].relative_to(data_dir).as_posix()
            mask_source = "ima_plus_plus_consensus"
        elif image_id in tschandl:
            mask_path = tschandl[image_id].relative_to(data_dir).as_posix()
            mask_source = "ham10000_tschandl_semi_auto"
        stats[mask_source or "none"] += 1
        if mask_source:
            per_class_mask[labels[image_id]][mask_source] += 1
        lesion = lesion_ids.get(image_id, "")
        rows.append(
            {
                "image_id": image_id,
                "image_path": f"raw/images/{image_id}.jpg",
                "class_label": labels[image_id],
                "mask_path": mask_path,
                "mask_source": mask_source,
                "patient_id": "",
                "lesion_id": lesion,
                "source_release": "ISIC 2019 training",
                "image_hash": sha256_file(image_file),
                "group_id": lesion,
                "split": "",
            }
        )

    # --- Merge duplicate files into one group id ---
    # The same file is published under several ISIC ids, sometimes with
    # different lesion ids and labels. Lesion grouping alone would put one
    # image in two splits. group_id is the curated grouping key: the
    # lesion_id, except where a shared file hash merges several lesions
    # (group_id "dup-<hash>") or several no-lesion rows.
    n_dup_groups, n_dup_rows, n_merged_lesions, n_label_conflicts = merge_duplicate_groups(rows)
    print(f"Duplicate files merged: {n_dup_groups} groups, {n_dup_rows} rows, "
          f"{n_merged_lesions} groups join more than one lesion_id, "
          f"{n_label_conflicts} groups have conflicting labels")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    joined = sum(1 for r in rows if r["mask_source"])
    report = {
        "classification_cohort_total": len(rows),
        "class_counts": dict(Counter(r["class_label"] for r in rows)),
        "joined_subset_size": joined,
        "mask_source_counts": dict(stats),
        "mask_coverage_by_class": {
            cls: dict(per_class_mask[cls]) for cls in sorted(per_class_mask)
        },
        "rows_without_lesion_id": n_missing_lesion,
        "duplicate_file_groups": n_dup_groups,
        "duplicate_file_rows": n_dup_rows,
        "duplicate_groups_joining_more_than_one_lesion": n_merged_lesions,
        "duplicate_groups_with_conflicting_labels": n_label_conflicts,
        "mask_priority": ["isic2018_task1_expert", "ima_plus_plus_consensus",
                          "ham10000_tschandl_semi_auto"],
        "ima_consensus_kinds": dict(Counter(kind for _, kind in ima.values())),
        "sources": {
            "images": "ISIC 2019 training, https://challenge.isic-archive.com/data/#2019, CC BY-NC 4.0",
            "isic2018_task1_expert": "ISIC 2018 Task 1 training ground truth, expert masks",
            "ham10000_tschandl_semi_auto": "Tschandl HAM10000 segmentations (Harvard Dataverse doi:10.7910/DVN/DBW86T), semi-automatic, NOT expert-drawn",
            "ima_plus_plus_consensus": "IMA++ (Zenodo doi:10.5281/zenodo.14201693), majority-vote consensus preferred, then STAPLE, then single annotation",
        },
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Manifest written: {out_path} ({len(rows)} rows)")
    print(f"Joined subset size (computed, not guessed): {joined}")
    print(f"Mask counts: {dict(stats)}")
    print(f"Join report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
