# Data Card: ISIC 2019 Classification Cohort with Joined Masks

Date: 2026-11-16
Status: data downloaded, manifest built, split frozen, audit passed.
Supervisor sign-off (D1, D4) is still pending; see "Open items" below.
No training has run. No results exist yet.

## Sources

### Classification images and labels

Source: ISIC 2019 Challenge training set.
Challenge page: https://challenge.isic-archive.com/data/#2019
Download URL: https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip
Download date: 2026-11-16
Licence: CC BY-NC 4.0

Files in `research/data/raw/`:

| File | Size (bytes) | SHA256 |
| --- | --- | --- |
| ISIC_2019_Training_Input.zip | 9,771,618,190 | 5075020b720c8f1b9b7f3ff85326c55ce0435e5906c41fbd338994feef886df1 |
| ISIC_2019_Training_GroundTruth.csv | 1,291,479 | aa88e9638fe4df9ef330dc4ba22fa4bd475c44af692fffb870c73091ab25cdcd |
| ISIC_2019_Training_Metadata.csv | 1,214,351 | d93994a8ed201d474de9a7af7e17ec30929cbc4a5220659ecbde17cbe83e9316 |
| ATTRIBUTION_2019.txt | 1,017 | ffbd83d501cddffa (from DOWNLOAD_LOG.json) |

Full hashes for every file in `raw/` are in `raw/DOWNLOAD_LOG.json`.
The zip contains 25,331 JPGs, all extracted to `raw/images/`.

### Mask sources

| Source | What it is | Files | Size (bytes) | SHA256 |
| --- | --- | --- | --- | --- |
| ISIC 2018 Task 1 training ground truth | Expert-drawn masks, 2,594 images | ISIC2018_Task1_Training_GroundTruth.zip | 27,402,895 | 99f8b2bb3c4d6af483362010715f7e7d5d122d9f6c02cac0e0d15bef77c7604c |
| HAM10000 Tschandl segmentations | Semi-automatic masks (neural network generated, dermatologist corrected), 10,015 images | HAM10000_segmentations_lesion_tschandl.zip | 10,808,743 | 6d88d7df8cc806c938932939d50c17fb9ad206c143343e4702c81cf3453c1e7a |
| IMA++ | Consensus masks, 14,967 images / 22,472 annotations | ima_plus_plus_segs.zip, ima_plus_plus_seg_metadata.csv, ima_plus_plus_img_metadata.csv | 162,307,938 / 3,150,634 / 2,925,294 | 4141feef60a168d5c699599e0a2089e6c689661ba6630459a138721cbf74ddc2 / e8cfb2f6d9366ab5b06a61883a97798af2a61ef2a714d228674bf40b0ff5c9d0 / 5ebc23efdd91de68cc6df6e04365023f2318de574cc23b585ea64b5a800c6942 |

Provenance:

- ISIC 2018 Task 1: `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip`
- Tschandl: Harvard Dataverse, DOI 10.7910/DVN/DBW86T. The zip also carried one `__MACOSX/._ISIC_0025504_segmentation.png` AppleDouble sidecar file; it is metadata, not a mask, and was deleted after extraction. Real mask count is 10,015.
- IMA++: Zenodo record 14201693, DOI 10.5281/zenodo.14201693; arXiv:2512.21472 (preprint). Consensus naming: majority vote `*_MV_MV_MV_MV.png`, STAPLE `*_ST_ST_ST_ST.png`.
- HAM10000_metadata.tab (Harvard Dataverse file id 4338392) was also downloaded. It fills 0 of the missing lesion_ids; see "Known limits".

Mask priority (recorded in `research/scripts/build_manifest.py`): expert masks first, then IMA++ consensus (majority vote first, then STAPLE, then single annotation), then Tschandl semi-automatic masks. A multi-annotated IMA++ image with no consensus row gets no IMA++ mask; one annotator is never picked arbitrarily.

## Classification cohort

Full ISIC 2019 training ground truth: 25,331 rows.
Four-class subset used for this project: 23,344 images.

| Class | Count |
| --- | --- |
| Nevus (NV) | 12,875 |
| Melanoma (MEL) | 4,522 |
| Basal cell carcinoma (BCC) | 3,323 |
| Benign keratosis (BKL) | 2,624 |
| Total | 23,344 |

Excluded classes (present in ISIC 2019, not used): actinic keratosis 867, squamous cell carcinoma 628, vascular lesion 253, dermatofibroma 239.

## Joined mask subset (explainability cohort)

Joined subset size, counted from the join, not guessed: **10,259 images** (43.9% of 23,344).

| Mask source | Images joined |
| --- | --- |
| ISIC 2018 Task 1 expert | 772 |
| IMA++ consensus | 56 |
| HAM10000 Tschandl semi-automatic | 9,431 |
| No mask | 13,085 |
| Total | 23,344 |

Why IMA++ contributes only 56: 828 IMA++ images are in the 4-class subset, but 772 of them already have a higher-priority mask (expert or, for the rest, the priority order puts expert first and Tschandl covers most of the remainder). Only 56 images reach IMA++ as their best available mask.

Coverage per class:

| Class | Total | With mask | Coverage | Expert | IMA++ | Tschandl |
| --- | --- | --- | --- | --- | --- | --- |
| Melanoma | 4,522 | 1,291 | 28.5% | 164 | 14 | 1,113 |
| Nevus | 12,875 | 7,353 | 57.1% | 608 | 40 | 6,705 |
| Basal cell carcinoma | 3,323 | 514 | 15.5% | 0 | 0 | 514 |
| Benign keratosis | 2,624 | 1,101 | 42.0% | 0 | 2 | 1,099 |
| Total | 23,344 | 10,259 | 43.9% | 772 | 56 | 9,431 |

Coverage per split (from `split_manifest.csv`):

| Split | Rows | With mask | Expert | IMA++ | Tschandl |
| --- | --- | --- | --- | --- | --- |
| Train | 16,340 | 7,185 | 548 | 36 | 6,601 |
| Validation | 3,502 | 1,548 | 122 | 11 | 1,415 |
| Test | 3,502 | 1,526 | 102 | 9 | 1,415 |
| Total | 23,344 | 10,259 | 772 | 56 | 9,431 |

The annotated test cohort for IoU evaluation is the 1,526 masked test images. The 13,085 images without a mask are excluded from IoU only; they stay in classification training and evaluation.

## Frozen split

File: `research/data/split_manifest.csv` (same rows as `manifest.csv` plus the `split` column).
Seed: 42. Fractions: train 0.70, validation 0.15, test 0.15.
Grouping: the manifest's `group_id`, which is the lesion_id, except where
a shared file hash merged rows into one `dup-<hash>` group (see
"Duplicate files" below). One no-lesion row is grouped through its
duplicate twin, so the split fallback count is 2,083, one less than the
2,084 rows without a lesion_id.
Groups: 13,093.

| Split | Rows | Nevus | Melanoma | Benign keratosis | Basal cell carcinoma |
| --- | --- | --- | --- | --- | --- |
| Train | 16,340 | 8,977 | 3,134 | 1,813 | 2,416 |
| Validation | 3,502 | 1,903 | 704 | 423 | 472 |
| Test | 3,502 | 1,995 | 684 | 388 | 435 |

Overlap check (run by the split command, exit code 0): 0 shared image ids, 0 shared lesion ids, 0 shared groups, and 0 shared duplicate files across splits. The same split file is used for all 3 models.

## Duplicate files

The audit found 84 rows in 42 duplicate pairs: identical files (same
SHA256, same pixels) published under two different ISIC ids. They are
grouped, not dropped. The manifest builder merges rows that share a
lesion_id or a file hash into one `group_id` (15 merged groups, 97 rows).
Three of those groups join more than one lesion_id, and one group has
conflicting labels: the same file is labelled melanoma under one id and
nevus under another (lesions BCN_0003560 and BCN_0000237 share two files
between them). Before this merge, 3 duplicate pairs sat across the
train/val boundary; after it, the duplicate-file overlap is 0. The
conflicting-label rows stay in the data, grouped together, because the
gate requires grouping, not silent dropping. The thesis must report this:
the same image appears twice with two different diagnoses, so training
sees a contradictory label pair.

## Audit

Report: `research/artifacts/audit_report.json`. Passed: true.

- Images checked: 23,344; images that fail to open: 0.
- Labels outside the 4 classes: 0.
- Duplicate image ids with conflicting labels: 0.
- Masks checked: 10,259; bad masks (not binary, wrong size, or empty): 0.
- Masks missing: 13,085, counted and excluded from IoU only, not hidden.
- Exact duplicates: 84 files in 42 duplicate pairs (same SHA256 and same
  pixels under two ids), grouped into 15 merged groups, not dropped.
  See "Duplicate files" above.

`make check` passes (py_compile on all Python files under `research/`).
Test suite: 78 passed with the project venv (`.venv/bin/python -m pytest tests/`), including 2 new tests for duplicate-file grouping and duplicate-hash overlap.
Note: `make test` as written uses system `python3`, which has no pytest installed on this VM, so it fails before running anything. Run the tests with the venv python. During this check one test assertion in `tests/test_figures.py` was wrong about which skip reason fires first (it expected "manifest", the code correctly reports the missing `per_image_iou.csv` first); the assertion was corrected to match the real behaviour. No model or data code was changed by that fix.

## Known limits

1. 2,084 of 23,344 rows (8.9%) have no lesion_id in the ISIC 2019 metadata, so 2,083 of them fell back to image_id grouping in the split (one row is grouped through its duplicate twin). Image-level grouping cannot prove lesion independence for those rows. Most of them (2,074) are `_downsampled` images whose base ids are not in the training set, so the lesion_id cannot be recovered. HAM10000_metadata.tab fills 0 of them.
2. No patient_id exists in any source. The `patient_id` column in the manifest is empty for every row; it was never invented.
3. ISIC 2019 contains HAM10000, so it is not independent of ISIC 2018. The 2018 expert masks and the Tschandl masks overlap the same lesion pool; this is a stated design property, not a leak in the split, because the split groups by lesion_id.
4. Tschandl masks are semi-automatic (neural network generated, dermatologist corrected), not expert-drawn. Only the 772 ISIC 2018 Task 1 masks are expert-drawn.
5. IMA++ is a preprint (arXiv:2512.21472) and contributes only 56 masks after priority; its value in this project is small.
6. Mask coverage is uneven across classes: basal cell carcinoma has only 15.5% coverage and no expert masks at all. IoU results for BCC will rest on semi-automatic masks only.
7. Per-class lesion coverage: melanoma 4,185/4,522 lesions have an id; nevus 11,326/12,875; BCC 3,323/3,323; BKL 2,426/2,624. Distinct lesion_ids in the subset: 11,013; maximum 31 images per lesion; 4,531 lesions have more than one image.
8. Download note: the ISIC 2019 zip (9.7 GB) was downloaded with a resume loop. The server repeatedly closed the transfer near the end (curl error 18, and twice a clean exit with a few MB missing). Each attempt resumed from the true current file size; the final file is exactly 9,771,618,190 bytes and its central directory lists 25,331 JPGs, and the audit opened all 23,344 subset images successfully.
9. Duplicate files: 42 pairs of byte-identical images under different ISIC ids, including one merged group where the same file carries two different labels (melanoma and nevus). They are grouped into one split, not dropped, and the thesis must disclose the contradictory labels.

## Licence and citation

- ISIC 2019 data: CC BY-NC 4.0. Cite the ISIC 2019 challenge (Codella et al.) and the ISIC Archive.
- HAM10000 / Tschandl et al. 2018; Tschandl segmentations: Harvard Dataverse DOI 10.7910/DVN/DBW86T.
- IMA++: Zenodo DOI 10.5281/zenodo.14201693; arXiv:2512.21472.
- ISIC 2018 Task 1: ISIC 2018 challenge, Task 1 (lesion segmentation).

## Files produced

- `research/data/manifest.csv` (23,344 rows)
- `research/data/split_manifest.csv` (23,344 rows, frozen split, seed 42)
- `research/data/mask_join_report.json` (join counts per class and source)
- `research/data/raw/DOWNLOAD_LOG.json` (source URL, date, SHA256 per file)
- `research/artifacts/audit_report.json` (audit result, passed)
- `research/scripts/build_manifest.py` (the join logic, mask priority, and duplicate-file merge)
- `research/src/lesion_fyp/data/splits.py` (group_id-first grouping, duplicate-hash overlap check)
- `research/src/lesion_fyp/cli.py` (split output now prints duplicate-file overlap)
- `research/tests/test_splits.py` (2 new duplicate tests; `group_by` label updated to `group_id`)

## Disk usage

`research/data/` totals about 19 GB: `raw/` 19 GB, of which `raw/images/` is 9.2 GB (25,331 JPGs), `raw/masks/` is 456 MB, and the training zip is 9.7 GB. Free space on the VM after extraction: 59 GB.

## Open items

- Supervisor sign-off on D1 (ISIC 2019 plus joined masks) and D4 (research-only, no web app) is still pending in `DECISIONS.md`. The Milestone 1 gate cannot fully pass until it is recorded with a date.
- No GPU session is running. Training (Milestone 2) needs a Kaggle or Colab GPU session; the user plans to train on Kaggle themselves with `research/notebooks/kaggle_train.ipynb`.
