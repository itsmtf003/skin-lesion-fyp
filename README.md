# Explainable EfficientNet-ViT Hybrid for Skin Lesion Classification

Code and reproducibility files for a leak-free, multi-seed benchmark of EfficientNet-B0, ViT-Small, and a sequential EfficientNet-B0 + ViT-Small hybrid on the four-class ISIC 2019 subset (melanoma, nevus, basal cell carcinoma, and benign keratosis).

## Study design

- 23,344 images: MEL 4,522; NV 12,875; BCC 3,323; BKL 2,624.
- Frozen lesion- and file-hash-grouped split: 16,340 train, 3,502 validation, 3,502 test.
- Ground-truth masks joined for 10,259 images overall and 1,553 held-out test images.
- Three architectures, three seeds each (42, 123, 2026), 224 x 224 inputs, class-weighted focal loss.
- Explainability: Grad-CAM, Grad-CAM++, and EigenCAM scored by IoU against masks at threshold 0.5, with an area-matched centred-disc baseline.
- Efficiency: parameters, GFLOPs, checkpoint size, peak GPU memory, and latency.

The exact Kaggle training notebook used for the reported runs is `research/notebooks/kaggle_train_v2_3_isic2019.ipynb`. Set `MODEL` and `SEED` in its first configuration cell for each run.

## Results

Summary values are in `results/results_summary.csv`. The frozen split is in `results/split_manifest.csv`. Dataset images and masks are not redistributed here; obtain them from the ISIC Archive and the mask sources cited in the paper.

## Figures

Paper figures are in `figures/`: sample lesions and masks, study architecture, classification comparison, IoU comparison, and ViT-Small seed 42 Grad-CAM, Grad-CAM++, and EigenCAM heatmaps. The heatmap figure is included as PNG and 300 dpi TIFF.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Authors

Aamir Akbar, Muhammad Taha, Muhammad Idrees Sajid, and Shiza Riaz Memon, Department of Computer Science, Sindh Madressatul Islam University, Karachi, Pakistan.
