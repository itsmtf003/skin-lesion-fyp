"""Manual Grad-CAM, implemented here so it works with our 3 models.

No dependency on pytorch-grad-cam. This file uses forward and backward
hooks only, with torch. It works in eval mode, with gradient tracking on.

Target layers, fixed by the plan:
- EfficientNet-B0: final convolutional feature layer (conv_head, 7x7).
- ViT-Small: normalisation before the last attention block
  (blocks[-1].norm1). Its output is tokens, not a picture grid.
- Hybrid: convolutional refinement layer (refinement[0], B x 256 x 7 x 7).

How Grad-CAM works, in simple words:
1. Run the image through the model and keep the target layer output.
2. Take the score for the target class and run it backwards.
3. The gradient shows how much each channel mattered.
4. Weight each channel by its average gradient, add them up, keep only
   the positive part. That is the heatmap.
5. Normalise the heatmap to 0 to 1 and resize it to 224 x 224.

If the gradient is zero or missing, the heatmap would be flat and
meaningless. This code raises a clear error in that case, instead of
returning a fake heatmap.
"""
import torch
import torch.nn.functional as F


def _search_module(model, name):
    """Find a submodule by exact name, or by substring, in named_modules."""
    modules = dict(model.named_modules())
    if name in modules:
        return modules[name]
    for key, mod in modules.items():
        if name in key:
            return mod
    return None


def _last_block_norm1(model):
    """Find the norm1 of the last transformer block, if the model has one.

    timm names blocks blocks.0.norm1, blocks.1.norm1, and so on, up to
    blocks.11.norm1 for ViT-Small. Pick the highest block index.
    Returns None if the model has no transformer blocks.
    """
    import re

    best_index = -1
    best_mod = None
    for key, mod in model.named_modules():
        match = re.search(r"blocks\.(\d+)\.norm1$", key)
        if match and int(match.group(1)) > best_index:
            best_index = int(match.group(1))
            best_mod = mod
    return best_mod


def resolve_target_module(model, target_layer_name=None):
    """Find the target layer module for Grad-CAM.

    If target_layer_name is given, search for it by name. If it is None
    or "auto", guess from the model type:
    - Hybrid: refinement[0] (the 3x3 conv, B x 256 x 7 x 7).
    - EfficientNet: conv_head (the final conv, B x 1280 x 7 x 7).
    - ViT: blocks[-1].norm1 (norm before the last attention block).
    - Any other model: the last Conv2d layer found.
    Raises ValueError if no target layer can be found.
    """
    if target_layer_name and target_layer_name != "auto":
        if "blocks.-1.norm1" in target_layer_name:
            mod = _last_block_norm1(model)
            if mod is not None:
                return mod
        mod = _search_module(model, target_layer_name)
        if mod is None:
            raise ValueError(
                f"Target layer {target_layer_name!r} not found in model. "
                "Try 'auto', 'conv_head', 'refinement', or 'blocks.-1.norm1'."
            )
        return mod
    # Auto mode: try the known layers in order.
    for name in ("refinement.0", "refinement", "conv_head"):
        mod = _search_module(model, name)
        if mod is not None:
            return mod
    mod = _last_block_norm1(model)
    if mod is not None:
        return mod
    # Fallback: last Conv2d layer in the model.
    last_conv = None
    for mod in model.modules():
        if isinstance(mod, torch.nn.Conv2d):
            last_conv = mod
    if last_conv is not None:
        return last_conv
    raise ValueError("No target layer found. Pass target_layer_name explicitly.")


def _cam_from_spatial(activations, gradients):
    """Build a heatmap from a B x C x H x W activation and gradient.

    Returns a 1 x H x W heatmap, normalised to 0 to 1.
    """
    if activations.dim() != 4 or gradients.dim() != 4:
        raise ValueError(f"Expected 4D spatial tensors, got {tuple(activations.shape)} and {tuple(gradients.shape)}")
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def _cam_from_tokens(activations, gradients):
    """Build a heatmap from B x N x C token activations and gradients.

    The first token is the class token. Drop it. The rest are spatial
    tokens on a square grid (196 tokens is 14x14 for ViT, 49 is 7x7).
    Returns a 1 x grid x grid heatmap, normalised to 0 to 1.
    """
    if activations.dim() != 3 or gradients.dim() != 3:
        raise ValueError(f"Expected 3D token tensors, got {tuple(activations.shape)} and {tuple(gradients.shape)}")
    spatial_act = activations[:, 1:, :]
    spatial_grad = gradients[:, 1:, :]
    n_tokens = spatial_act.shape[1]
    grid = int(n_tokens ** 0.5)
    if grid * grid != n_tokens:
        raise ValueError(f"Token count {n_tokens} is not a square grid, cannot reshape to a heatmap")
    weights = spatial_grad.mean(dim=1, keepdim=True)
    cam = (weights * spatial_act).sum(dim=2)
    cam = F.relu(cam)
    cam = cam.reshape(1, 1, grid, grid)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def generate_gradcam(model, image_tensor, target_class, target_layer_name=None):
    """Generate a Grad-CAM heatmap for one image.

    Args:
        model: a torch model. It is put in eval mode.
        image_tensor: a tensor of shape (3, 224, 224) or (1, 3, 224, 224).
        target_class: int, 0 to 3 (melanoma, nevus, basal cell carcinoma,
            benign keratosis).
        target_layer_name: name of the target layer, or None / "auto".

    Returns:
        A numpy array of shape (224, 224), float, values in 0 to 1.

    Raises:
        RuntimeError: if the gradient is missing or all zero.
        ValueError: if the input shape or target layer is wrong.
    """
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.dim() != 4 or image_tensor.shape[1] != 3:
        raise ValueError(f"Expected (1, 3, 224, 224), got {tuple(image_tensor.shape)}")
    if image_tensor.shape[2] != 224 or image_tensor.shape[3] != 224:
        raise ValueError(f"Expected 224 x 224 input, got {tuple(image_tensor.shape[2:])}")
    if int(target_class) not in (0, 1, 2, 3):
        raise ValueError(f"target_class must be 0, 1, 2, or 3, got {target_class}")

    model.eval()
    target = resolve_target_module(model, target_layer_name)

    captured = {}

    def forward_hook(module, inp, out):
        captured["activations"] = out

    def backward_hook(module, grad_in, grad_out):
        captured["gradients"] = grad_out[0]

    handle_f = target.register_forward_hook(forward_hook)
    handle_b = target.register_full_backward_hook(backward_hook)
    try:
        with torch.enable_grad():
            x = image_tensor.clone().detach().requires_grad_(True)
            logits = model(x)
            if logits.dim() != 2 or logits.shape[0] != 1:
                raise ValueError(f"Expected (1, num_classes) logits, got {tuple(logits.shape)}")
            if int(target_class) >= logits.shape[1]:
                raise ValueError(f"target_class {target_class} is outside the {logits.shape[1]} model classes")
            score = logits[0, int(target_class)]
            model.zero_grad(set_to_none=True)
            score.backward()
    finally:
        handle_f.remove()
        handle_b.remove()

    activations = captured.get("activations")
    gradients = captured.get("gradients")
    if activations is None:
        raise RuntimeError("Grad-CAM failed: no activations were captured from the target layer.")
    if gradients is None:
        raise RuntimeError(
            "Grad-CAM failed: no gradient reached the target layer. "
            "Check that the model is in eval mode with grad tracking on."
        )
    if not torch.isfinite(gradients).all():
        raise RuntimeError("Grad-CAM failed: gradient contains non-finite values.")
    if float(gradients.abs().max()) == 0.0:
        raise RuntimeError(
            "Grad-CAM failed: gradient is all zero at the target layer. "
            "The heatmap would be flat. This can happen if the target layer "
            "is after the class token path or if gradients were disabled."
        )
    if activations.dim() == 4:
        cam = _cam_from_spatial(activations, gradients)
    elif activations.dim() == 3:
        cam = _cam_from_tokens(activations, gradients)
    else:
        raise ValueError(f"Target layer output has unsupported shape {tuple(activations.shape)}")
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    heatmap = cam[0, 0].detach().cpu().numpy().astype("float32")
    heatmap = heatmap - heatmap.min()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap


def predict_and_explain(model, image_tensor, target_layer_name=None):
    """Predict one image and explain it with Grad-CAM for the predicted class.

    Returns a dict with predicted_index, scores (list of 4 floats),
    and heatmap (224 x 224 numpy array, 0 to 1).
    """
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor)
        scores = torch.softmax(logits, dim=1)[0].tolist()
    predicted = int(max(range(len(scores)), key=lambda i: scores[i]))
    heatmap = generate_gradcam(model, image_tensor, predicted, target_layer_name)
    return {"predicted_index": predicted, "scores": [float(s) for s in scores], "heatmap": heatmap}
