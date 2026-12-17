"""Split tests. Synthetic rows only, no real data.

Splits group by the manifest's group_id, which is the lesion_id except
where the builder merged rows that share a file hash. A lesion, and a
duplicated file, must never appear in two splits.
"""
import warnings

import pytest

from lesion_fyp.data.splits import check_split_overlap, make_group_aware_split

CLASSES_4 = ["melanoma", "nevus", "basal_cell_carcinoma", "benign_keratosis"]


def _rows():
    rows = []
    for i in range(32):
        rows.append(
            {
                "image_id": f"IMG_{i:03d}",
                "class_label": CLASSES_4[i % 4],
                "group_id": f"G{i // 4}",
                "patient_id": "",
                # 4 images share one lesion id, like ISIC duplicates.
                "lesion_id": f"LES_{i // 4:03d}",
                "split": "",
            }
        )
    return rows


def test_split_covers_all_rows_and_no_overlap():
    rows, summary = make_group_aware_split(_rows(), seed=42)
    assert len(rows) == 32
    assert {r["split"] for r in rows} <= {"train", "val", "test"}
    assert summary["total"] == 32
    assert summary["group_by"] == "group_id"
    assert summary["rows_with_lesion_id"] == 32
    assert summary["rows_fallback_image_group"] == 0
    overlap = check_split_overlap(rows)
    assert overlap["passed"] is True
    assert all(v == 0 for v in overlap["image_id_overlap"].values())
    assert all(v == 0 for v in overlap["group_overlap"].values())
    assert all(v == 0 for v in overlap["lesion_id_overlap"].values())
    assert all(v == 0 for v in overlap["duplicate_hash_overlap"].values())


def test_lesion_stays_in_one_split():
    rows, _ = make_group_aware_split(_rows(), seed=123)
    by_lesion = {}
    for row in rows:
        by_lesion.setdefault(row["lesion_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_lesion.values())


def test_group_stays_in_one_split():
    rows, _ = make_group_aware_split(_rows(), seed=123)
    by_group = {}
    for row in rows:
        by_group.setdefault(row["group_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_group.values())


def test_duplicate_file_hash_groups_rows_with_different_lesion_ids():
    rows = _rows()
    # Same file published under two ids with different lesion ids, like the
    # ISIC 2019 duplicates. The builder gives both rows one group_id, and
    # the split must keep them in one split.
    rows[0]["image_hash"] = "aaa"
    rows[1]["image_hash"] = "aaa"
    rows[0]["lesion_id"] = "LES_A"
    rows[1]["lesion_id"] = "LES_B"
    rows[0]["group_id"] = "dup-aaa"
    rows[1]["group_id"] = "dup-aaa"
    split_rows, _ = make_group_aware_split(rows, seed=42)
    assert split_rows[0]["split"] == split_rows[1]["split"]


def test_overlap_check_catches_duplicate_hash_leakage():
    rows = _rows()
    rows[0]["split"] = "train"
    rows[1]["split"] = "test"
    # Same file hash in two splits is leakage, even with different ids.
    rows[0]["image_hash"] = "aaa"
    rows[1]["image_hash"] = "aaa"
    overlap = check_split_overlap(rows)
    assert overlap["passed"] is False
    assert overlap["duplicate_hash_overlap"]["train-test"] > 0


def test_overlap_check_catches_lesion_leakage():
    rows = _rows()
    rows[0]["split"] = "train"
    # Same lesion id in test is leakage, even with a different image id.
    rows[1]["split"] = "test"
    overlap = check_split_overlap(rows)
    assert overlap["passed"] is False
    assert overlap["lesion_id_overlap"]["train-test"] > 0


def test_overlap_check_catches_leakage():
    rows = _rows()
    rows[0]["split"] = "train"
    rows[1]["split"] = "train"
    # Same image id in two splits is leakage.
    rows[1]["image_id"] = rows[0]["image_id"]
    rows[1]["split"] = "test"
    overlap = check_split_overlap(rows)
    assert overlap["passed"] is False


def test_missing_lesion_id_falls_back_with_warning():
    rows = _rows()
    for row in rows:
        row["lesion_id"] = ""
        row["patient_id"] = ""
        row["group_id"] = ""
    with pytest.warns(UserWarning, match="fell back to image_id grouping"):
        split_rows, summary = make_group_aware_split(rows, seed=42)
    assert summary["rows_with_lesion_id"] == 0
    assert summary["rows_fallback_image_group"] == 32
    assert summary["fallback_warning"] != ""
    assert len(split_rows) == 32


def test_missing_lesion_id_but_patient_id_present_no_fallback():
    rows = _rows()
    for i, row in enumerate(rows):
        row["lesion_id"] = ""
        row["patient_id"] = f"PAT_{i // 4:03d}"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, summary = make_group_aware_split(rows, seed=42)
    assert summary["rows_fallback_image_group"] == 0
