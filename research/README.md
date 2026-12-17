# Research package

This folder holds the research work: data, models, training, evaluation.
This project is research-only. There is no web app deliverable. The optional local demo tool is `research/scripts/gradio_app.py`. It imports this package. It does not copy the model code.

## Install

On Kaggle or Colab, from the repo root:

```
pip install -e research/
```

That installs the package `lesion_fyp` in editable mode. Changes to the code take effect without reinstalling.

On a laptop, install only for code checks. Do not train on a laptop.

## Use the CLI

From `research/`:

```
python -m lesion_fyp.cli audit --manifest data/manifest.csv --report artifacts/audit_report.json
python -m lesion_fyp.cli split --manifest data/manifest.csv --out data/split_manifest.csv
python -m lesion_fyp.cli train --config configs/efficientnet.yaml --seed 42
python -m lesion_fyp.cli evaluate --config configs/eval.yaml --run artifacts/runs/E01-efficientnet-seed42
python -m lesion_fyp.cli export --run artifacts/runs/E03-hybrid-seed42 --out artifacts/exports
python -m lesion_fyp.cli figures --run artifacts/runs/E03-hybrid-seed42 --out artifacts/figures
```

Figures read only from real run outputs. Each figure is saved as a 300 DPI PNG and a PDF.
A missing input skips that figure with a message; no number is ever invented.
See `src/lesion_fyp/figures.py`. For several seeds, pass several `--run` and
`--explain` folders and the IoU chart shows mean plus/minus standard deviation.
For the teacher demo: `python -m lesion_fyp.cli figures --run artifacts/demo_m3 --out artifacts/demo_m3/figures --demo`.
Demo figures are labelled as demo outputs.

Run `python -m lesion_fyp.cli --help` for the full list.

## Layout

- `configs/` - YAML settings. One file per concern. Change settings here, not in code.
- `src/lesion_fyp/data/` - manifest, audit, splits, transforms.
- `src/lesion_fyp/models/` - EfficientNet, ViT, Hybrid.
- `src/lesion_fyp/training/` - training loop, checkpoints.
- `src/lesion_fyp/evaluation/` - metrics.
- `src/lesion_fyp/figures.py` - thesis/paper figures from real run outputs (PNG + PDF).
- `src/lesion_fyp/explainability/` - Grad-CAM, Grad-CAM++, EigenCAM, IoU, disc baseline. See its README.
- `src/lesion_fyp/evaluation/profile.py` - computational profiling (parameters, GFLOPs, latency).
- `src/lesion_fyp/inference.py` - shared predict interface for the CLI and the optional local demo tool.
- `data/` - manifest template only. Real data is NOT in git.
- `scripts/` - dataset download script.
- `notebooks/` - audit notebook, Kaggle training starter.
- `tests/` - pytest, synthetic fixtures only.
- `artifacts/` - run outputs. Not in git.
- `experiments/` - run matrix and log template.

## Dependencies

See `pyproject.toml`. Main ones: torch, torchvision, timm, pytorch-grad-cam, scikit-learn, Pillow, numpy, pandas, PyYAML.
Install them on Kaggle or Colab. The versions are pinned in `pyproject.toml` as minimum versions, not exact pins. Lock exact versions in the first real run folder as `environment.json`.
