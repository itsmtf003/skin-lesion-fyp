"""Build the real ViT-Small XAI heatmap figure from a trained checkpoint.

Example:
  python research/scripts/make_xai_figure.py \
    --checkpoint /path/to/vit-seed123-best.pth \
    --data-root /path/to/research/data \
    --split-csv results/split_manifest.csv \
    --output Figure_XAI_heatmaps.tiff

No image generation is used. Heatmaps are computed by Grad-CAM, Grad-CAM++
and EigenCAM from the supplied trained ViT-Small checkpoint.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms


SAMPLES = [
    ("Melanoma (MEL)", "ISIC_0033570"),
    ("Nevus (NV)", "ISIC_0000199"),
    ("Basal cell carcinoma (BCC)", "ISIC_0026593"),
    ("Benign keratosis (BKL)", "ISIC_0024814"),
]
CLASSES = ["MEL", "NV", "BCC", "BKL"]
LABEL_TO_INDEX = {
    "melanoma": 0,
    "nevus": 1,
    "basal_cell_carcinoma": 2,
    "benign_keratosis": 3,
}


def load_checkpoint(model, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    model.load_state_dict(checkpoint, strict=True)


def iou(binary_cam, gt_mask):
    union = np.logical_or(binary_cam, gt_mask).sum()
    return float(np.logical_and(binary_cam, gt_mask).sum() / union) if union else 0.0


def normalize_cam(cam):
    cam = np.maximum(cam, 0)
    cam = cam - cam.min()
    return cam / cam.max() if cam.max() > 0 else cam


def resize_cam(cam):
    return np.array(Image.fromarray((normalize_cam(cam) * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0


def compute_heatmaps(model, tensor, pred, device):
    captured = {}
    target = model.blocks[-1].norm1
    handle = target.register_forward_hook(lambda module, inp, out: captured.__setitem__("activations", out))
    try:
        x = tensor.clone().detach().requires_grad_(True)
        logits = model(x)
        activations = captured["activations"]
        grads = torch.autograd.grad(logits[0, pred], activations)[0]
    finally:
        handle.remove()
    # ViT tokens: drop class token, reshape 196 x 384 to 384 x 14 x 14.
    act = activations[0, 1:, :].transpose(0, 1).reshape(-1, 14, 14).detach().cpu().numpy()
    grad = grads[0, 1:, :].transpose(0, 1).reshape(-1, 14, 14).detach().cpu().numpy()

    gradcam = resize_cam((grad.mean(axis=(1, 2))[:, None, None] * act).sum(axis=0))

    grad2 = grad ** 2
    grad3 = grad2 * grad
    alpha = grad2 / (2 * grad2 + act.sum(axis=(1, 2))[:, None, None] * grad3 + 1e-7)
    weights = (np.maximum(grad, 0) * alpha).sum(axis=(1, 2))
    gradcam_plus = resize_cam((weights[:, None, None] * act).sum(axis=0))

    flat = act.reshape(act.shape[0], -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    u, _, _ = np.linalg.svd(flat, full_matrices=False)
    eigencam = resize_cam((flat.T @ u[:, 0]).reshape(14, 14))
    return {"Grad-CAM": gradcam, "Grad-CAM++": gradcam_plus, "EigenCAM": eigencam}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split-csv", default="results/split_manifest.csv")
    parser.add_argument("--output", default="Figure_XAI_heatmaps.tiff")
    parser.add_argument("--seed-label", default="123")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    rows = {r["image_id"]: r for r in csv.DictReader(open(args.split_csv, newline=""))}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=4).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    fig, axes = plt.subplots(4, 5, figsize=(10, 8.4), gridspec_kw={"hspace": 0.28, "wspace": 0.08})
    column_titles = ["Original", "Ground-truth outline", "Grad-CAM", "Grad-CAM++", "EigenCAM"]
    for j, title in enumerate(column_titles):
        axes[0, j].set_title(title, fontsize=10, fontweight="bold")

    for i, (class_name, image_id) in enumerate(SAMPLES):
        row = rows[image_id]
        if row["split"] != "test" or not row["mask_path"]:
            raise ValueError(f"{image_id} is not a masked held-out test image")
        pil = Image.open(data_root / row["image_path"]).convert("RGB").resize((224, 224))
        rgb = np.array(pil, dtype=np.float32) / 255.0
        gt = np.array(Image.open(data_root / row["mask_path"]).convert("L").resize((224, 224), Image.NEAREST)) > 127
        tensor = transform(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = int(model(tensor).argmax(dim=1).item())
        true_label = CLASSES[LABEL_TO_INDEX[row["class_label"]]]

        axes[i, 0].imshow(rgb)
        axes[i, 0].set_ylabel(f"{class_name}\n{image_id}\nTrue {true_label}, Pred {CLASSES[pred]}", fontsize=8)
        axes[i, 1].imshow(rgb)
        axes[i, 1].contour(gt, levels=[0.5], colors=["#D95D39"], linewidths=1.8)

        heatmaps = compute_heatmaps(model, tensor, pred, device)
        for j, (name, grayscale) in enumerate(heatmaps.items(), start=2):
            score = iou(grayscale >= 0.5, gt)
            coloured = plt.get_cmap("jet")(np.clip(grayscale, 0, 1))[:, :, :3]
            axes[i, j].imshow(np.clip(0.55 * rgb + 0.45 * coloured, 0, 1))
            axes[i, j].contour(gt, levels=[0.5], colors=["white"], linewidths=1.4)
            axes[i, j].set_xlabel(f"IoU = {score:.3f}", fontsize=9)

        for j in range(5):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    fig.suptitle(f"ViT-Small explainability heatmaps (seed {args.seed_label})", fontsize=13, fontweight="bold")
    fig.savefig(args.output, dpi=300, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    print(f"Wrote {args.output} at 300 dpi")


if __name__ == "__main__":
    main()
