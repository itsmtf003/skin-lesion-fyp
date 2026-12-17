"""Group-aware 70/15/15 split, grouped by lesion.

Rules:
- One group stays in one split. The group is the manifest's group_id,
  which is the lesion_id, except where the manifest builder merged rows
  that share a file hash (the same image published under several ids,
  sometimes with different lesion ids). group_id is checked before
  lesion_id, so a duplicate-merged group is never split apart by the
  lesion ids inside it.
  ISIC 2018 taught why: 10,015 images are only 7,470 unique lesions.
  Image-level splits put the same lesion in train and test and inflate
  accuracy by 1 to 3 percentage points. That must not happen here.
- If lesion_id is missing for a row, the split falls back to the image_id
  group for that row only, and the fallback is counted and written into
  the summary as a warning. A fallback group is one image, so it cannot
  prove lesion independence. Report the count in the data card.
- Class balance is kept close to the full set in each split, as far as groups allow.
- Exact split percentages may not be possible with groups. Group separation
  wins over exact percentages. Report the achieved percentages.
- The split is saved once and frozen. All 3 models use the same split file.
"""
import random
import warnings
from collections import Counter, defaultdict


def _group_key(row):
    """Group key for one row. The manifest's group_id first.

    group_id is the builder's curated grouping key: the lesion_id, except
    where the builder merged rows that share a file hash (the same image
    published under several ids, sometimes with different lesion ids).
    Lesion and patient ids are the fallback when the manifest has no
    group_id. Falls back to the image id only if none of them exists.
    The fallback is a single image, so it cannot prove lesion independence.
    """
    for col in ("group_id", "lesion_id", "patient_id"):
        value = (row.get(col) or "").strip()
        if value:
            return f"{col}:{value}"
    return f"image:{row.get('image_id', '')}"


def make_group_aware_split(rows, train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=42):
    """Assign a split to each row. Returns (rows_with_split, summary).

    rows are dicts. The returned rows are copies with the 'split' field set.
    Groups are shuffled with the given seed, then dealt to splits in order,
    keeping class balance as close as possible.
    """
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.0")
    groups = defaultdict(list)
    n_with_lesion_id = 0
    n_fallback_image_group = 0
    for row in rows:
        if (row.get("lesion_id") or "").strip():
            n_with_lesion_id += 1
        elif not (row.get("patient_id") or "").strip() and not (row.get("group_id") or "").strip():
            n_fallback_image_group += 1
        groups[_group_key(row)].append(row)
    if n_fallback_image_group:
        warnings.warn(
            f"{n_fallback_image_group} of {len(rows)} rows have no lesion_id, "
            "patient_id, or group_id and fell back to image_id grouping. "
            "Image-level grouping cannot prove lesion independence for those rows. "
            "Report this count in the data card.",
            UserWarning,
            stacklevel=2,
        )

    group_list = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(group_list)

    # Target counts, by number of images, not by number of groups.
    total = len(rows)
    targets = {"train": total * train_frac, "val": total * val_frac, "test": total * test_frac}
    counts = {"train": 0, "val": 0, "test": 0}
    assigned = {}

    # Deal the largest groups first so big groups do not break the balance at the end.
    group_list.sort(key=len, reverse=True)
    for group in group_list:
        # Pick the split furthest below its target, relative to target size.
        def deficit(split):
            return (targets[split] - counts[split]) / max(targets[split], 1)

        split = max(("train", "val", "test"), key=deficit)
        for row in group:
            assigned[row["image_id"]] = split
        counts[split] += len(group)

    out = []
    for row in rows:
        new_row = dict(row)
        new_row["split"] = assigned[row["image_id"]]
        out.append(new_row)

    summary = {
        "total": total,
        "num_groups": len(groups),
        "group_by": "group_id",
        "rows_with_lesion_id": n_with_lesion_id,
        "rows_fallback_image_group": n_fallback_image_group,
        "fallback_warning": (
            f"{n_fallback_image_group} rows fell back to image_id grouping "
            "(no lesion_id, patient_id, or group_id). Image-level grouping "
            "cannot prove lesion independence for those rows."
            if n_fallback_image_group
            else ""
        ),
        "counts": dict(counts),
        "fractions": {k: round(v / total, 4) if total else 0 for k, v in counts.items()},
        "class_counts_by_split": {
            split: dict(Counter(r["class_label"] for r in out if r["split"] == split))
            for split in ("train", "val", "test")
        },
    }
    return out, summary


def check_split_overlap(rows):
    """Check for leakage across splits. Returns a dict of overlap counts.

    Overlap is checked on image ids, group keys, lesion ids, and image
    file hashes. All counts must be 0 for the Milestone 1 gate to pass.
    The hash check catches the same file published under several ids,
    which image-id and lesion-id checks cannot see.
    """
    by_split = defaultdict(set)
    by_split_groups = defaultdict(set)
    by_split_lesions = defaultdict(set)
    by_split_hashes = defaultdict(set)
    for row in rows:
        split = row.get("split", "")
        by_split[split].add(row.get("image_id", ""))
        by_split_groups[split].add(_group_key(row))
        lesion = (row.get("lesion_id") or "").strip()
        if lesion:
            by_split_lesions[split].add(lesion)
        image_hash = (row.get("image_hash") or "").strip()
        if image_hash:
            by_split_hashes[split].add(image_hash)

    def _pair_overlap(a, b):
        return len(a & b)

    splits = ("train", "val", "test")
    image_overlap = {}
    group_overlap = {}
    lesion_overlap = {}
    duplicate_hash_overlap = {}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1:]:
            image_overlap[f"{s1}-{s2}"] = _pair_overlap(by_split[s1], by_split[s2])
            group_overlap[f"{s1}-{s2}"] = _pair_overlap(by_split_groups[s1], by_split_groups[s2])
            lesion_overlap[f"{s1}-{s2}"] = _pair_overlap(by_split_lesions[s1], by_split_lesions[s2])
            duplicate_hash_overlap[f"{s1}-{s2}"] = _pair_overlap(
                by_split_hashes[s1], by_split_hashes[s2]
            )

    return {
        "image_id_overlap": image_overlap,
        "group_overlap": group_overlap,
        "lesion_id_overlap": lesion_overlap,
        "duplicate_hash_overlap": duplicate_hash_overlap,
        "passed": all(v == 0 for v in image_overlap.values())
        and all(v == 0 for v in group_overlap.values())
        and all(v == 0 for v in lesion_overlap.values())
        and all(v == 0 for v in duplicate_hash_overlap.values()),
    }
