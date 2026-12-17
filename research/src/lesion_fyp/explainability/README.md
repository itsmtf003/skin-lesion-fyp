# Explainability: Milestone 3, built

Milestone 3 is built. Grad-CAM, Grad-CAM++, EigenCAM, and IoU are real code now, not an interface spec.

## What exists now

- `gradcam.py`: manual Grad-CAM with forward and backward hooks. No dependency on pytorch-grad-cam. Handles spatial layers (EfficientNet, Hybrid) and token layers (ViT). Raises a clear error if the gradient is zero.
- `gradcam_plus.py`: manual Grad-CAM++ with second- and third-order gradients, same target layers as Grad-CAM.
- `eigencam.py`: EigenCAM from the first principal component (SVD) of the activations. Class-independent: no gradient, no class score.
- `iou.py`: heatmap thresholding, IoU, cohort summary, and the centred-disc baseline. Pure Python plus numpy, so the IoU tests run without torch.
- `visualize.py`: 3-panel overlay pictures (original, heatmap, mask) with matplotlib and PIL.
- `evaluate.py`: cohort runner. One model, one manifest, one run folder. Runs all three methods on the same cohort. Writes per-image CSV, summary JSON, and a failure gallery list.
- `interface.py`: target-layer table, method list, and threshold policy (primary 0.5, sensitivity 0.3 and 0.7). Re-exports the real functions from iou.py.
- `__init__.py`: exports the public functions.

## Target layers

| Model | CAM target |
|---|---|
| EfficientNet-B0 | conv_head, final convolutional layer, B x 1280 x 7 x 7 |
| ViT-Small | blocks[-1].norm1, normalisation before the last attention block, 196 tokens reshaped to 14 x 14 |
| Hybrid | refinement[0], convolutional refinement layer, B x 256 x 7 x 7 |

## How to run it

Teacher demo, no dataset needed (synthetic image, clearly labelled):

```
python research/scripts/demo_milestone3.py
```

Real evaluation, needs trained checkpoints and real masks. All three methods run by default:

```
python -m lesion_fyp.cli explain --manifest data/split_manifest.csv --model hybrid_efficientnet_vit --run artifacts/runs/E03-hybrid-seed42 --out artifacts/explain/E03-hybrid-seed42
```

One method only:

```
python -m lesion_fyp.cli explain --manifest data/split_manifest.csv --model hybrid_efficientnet_vit --run artifacts/runs/E03-hybrid-seed42 --out artifacts/explain/E03-hybrid-seed42 --methods gradcam_plus
```

## The centred-disc baseline

A fixed disc, centred on the image, covering the same area as the reference mask. It uses no model and no image content. Report it next to every CAM IoU. In J Clin Med 2026 the disc was 0.4745, above Grad-CAM 0.2531 and Grad-CAM++ 0.3512. A CAM method that scores below the disc has not beaten a trivial baseline.

## What IoU does not mean

IoU measures where the heatmap overlaps the lesion. It does not prove the model reasoned correctly, and it does not make a heatmap a diagnosis. Say this in the thesis. EigenCAM is class-independent, so it cannot explain a class decision. Tschandl masks are semi-automatic, not expert-drawn, so say so wherever masks are reported.
