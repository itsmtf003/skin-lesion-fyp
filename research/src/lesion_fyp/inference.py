"""Shared prediction interface. Used by the CLI and by the optional local demo tool.

One function, one input format, one output format, for all 3 models.
This project is research-only. There is no web app deliverable. The
optional Gradio demo script (research/scripts/gradio_app.py) imports
this file. It must not copy model code.
"""
from pathlib import Path


def load_model_bundle(bundle_dir, device="cpu"):
    """Load an approved model bundle. Returns (model, bundle_info).

    A bundle is a folder with: best checkpoint, config.json, class labels,
    preprocessing settings, dataset and split ids, and checksums.
    Bundles are made in Milestone 2. No bundle exists yet, so this
    function raises a clear error until one does.
    """
    bundle_dir = Path(bundle_dir)
    config_path = bundle_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"No model bundle at {bundle_dir}. Train a model first (Milestone 2).")
    import json

    with config_path.open(encoding="utf-8") as f:
        bundle_info = json.load(f)
    model_name = bundle_info.get("model", "")
    from .models import build_efficientnet_b0, build_hybrid, build_vit_small

    builders = {
        "efficientnet_b0": build_efficientnet_b0,
        "vit_small": build_vit_small,
        "hybrid_efficientnet_vit": build_hybrid,
    }
    if model_name not in builders:
        raise ValueError(f"Unknown model in bundle: {model_name!r}")
    model = builders[model_name](num_classes=int(bundle_info.get("num_classes", 4)), pretrained=False)
    checkpoint = bundle_dir / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Bundle has no best checkpoint: {checkpoint}")
    from .training.checkpoint import load_checkpoint

    load_checkpoint(checkpoint, model, map_location=device)
    model.eval()
    return model, bundle_info


def predict_image(model, image_path, device="cpu"):
    """Predict one image. Returns a dict with class scores and predicted label.

    Scores sum to about 1. They are model outputs, not a guarantee of correctness.
    A normal upload has no IoU value. IoU needs a verified reference mask,
    which comes only from the research workflow in Milestone 3.
    """
    import torch
    from PIL import Image

    from .data.transforms import get_eval_transforms

    transform = get_eval_transforms()
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0)
    model_device = next(model.parameters()).device
    tensor = tensor.to(model_device)
    with torch.no_grad():
        logits = model(tensor)
        scores = torch.softmax(logits, dim=1)[0].tolist()
    classes = ["melanoma", "nevus", "basal_cell_carcinoma", "benign_keratosis"]
    predicted = int(max(range(len(scores)), key=lambda i: scores[i]))
    return {
        "predicted_class": classes[predicted],
        "predicted_index": predicted,
        "scores": {classes[i]: float(scores[i]) for i in range(len(classes))},
        "iou": None,
        "iou_note": "No reference mask for a normal upload. IoU is a research metric only.",
    }
