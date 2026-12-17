# Data folder

Real data is NOT in git. This folder holds only a template and instructions.

## What goes here

- `raw/` - untouched ISIC 2019 download, plus `DOWNLOAD_LOG.json`. Created by `research/scripts/download_isic2019.py`. Never edit files in `raw/`.
- `manifest.csv` - one row per image, built from the raw download. See `manifest_template.csv` for the columns.
- `split_manifest.csv` - the frozen 70/15/15 split, built by `python -m lesion_fyp.cli split`. Same file for all 3 models.
- `DATA_CARD.md` - one-page data card, written in Milestone 1, Step 1.7.

## Two cohorts

This project has two cohorts. Do not mix them up.

1. Classification cohort: ISIC 2019 4-class subset. MEL 4,522, NV 12,875, BCC 3,323, BKL 2,624. Total 23,344 images, from the 25,331-image ISIC 2019 training set (8 classes). Licence CC BY-NC 4.0. Source: https://challenge.isic-archive.com/data/#2019
2. Explainability cohort: the intersection of cohort 1 with masks joined on ISIC id. Mask sources: ISIC 2018 Task 1 expert masks (2,594), HAM10000 Tschandl masks (10,015, semi-automatic: neural-network generated, dermatologist-corrected, NOT expert-drawn), IMA++ consensus masks (14,967). The joined subset size is UNKNOWN until the ID join is computed. Never invent it. ISIC 2019 has no native masks.

## Expected counts (ISIC 2019 training, 4-class subset)

- Total: 23,344 images
- Melanoma: 4,522
- Nevus: 12,875
- Basal cell carcinoma: 3,323
- Benign keratosis: 2,624
- Masks: only for the joined explainability subset, not for every image. Count mask coverage per class and per split.

If your download has different counts, stop and check the source. Do not train on counts you cannot explain.

## Leakage rule

ISIC 2018 taught this lesson: 10,015 images are only 7,470 unique lesions. Image-level splits leak and inflate accuracy by 1 to 3 percentage points. Splits here MUST group by lesion_id. The same lesion_id must never appear in two splits. See `research/src/lesion_fyp/data/splits.py`.

## Manifest columns

image_id, image_path, class_label, mask_path, mask_source, patient_id, lesion_id, source_release, image_hash, group_id, split.

mask_source is one of: isic2018_task1_expert, ham10000_tschandl_semi_auto, ima_plus_plus_consensus, or empty (no mask). Use null (empty) for a missing patient_id, lesion_id, or mask_path. Never build a patient id from age or sex.

## What is here now

- `manifest_template.csv` - header row and 4 example rows, with fake ids, so the format is clear. These are NOT real data.
- `.gitkeep` - keeps this folder in git while real data is ignored.
