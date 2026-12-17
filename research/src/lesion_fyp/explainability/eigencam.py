"""EigenCAM: gradient-free attribution from the first principal component.

EigenCAM needs no class score and no gradient. It takes the activations
at the target layer, finds the direction that explains the most variance
across channels (the first principal component, via SVD), and projects
the activations onto it. The result is a heatmap of the dominant spatial
pattern in that layer.

How it works, in simple words:
1. Run the image through the model and keep the target layer output.
2. Reshape the activations so each spatial position is one row.
3. Run SVD. Take the first principal component.
4. The projection of each position onto that component is the heatmap.
   Take the absolute value (the sign of a principal component is arbitrary),
   then normalise to 0 to 1.

Target layers are the same as Grad-CAM (see gradcam.py):
- EfficientNet-B0: conv_head. ViT-Small: blocks[-1].norm1.
- Hybrid: refinement[0].
The same image, cohort, and threshold policy (0.5 primary, 0.3 and 0.7
sensitivity) apply, so EigenCAM results compare directly with Grad-CAM
and Grad-CAM++. The centred-disc baseline is reported next to every IoU.

Note: EigenCAM is class-independent. It shows what the layer responds to
most, not what supports one class. The target_class argument is accepted
for a shared call shape and is ignored. Say this in the thesis.

This file uses forward hooks and torch SVD only. It does not depend on
pytorch-grad-cam, so it stays consistent with gradcam.py.
"""
import torch
import torch.nn.functional as F

from .gradcam import resolve_target_module


def _eigencam_from_spatial(activations):
    """Build an EigenCAM heatmap from a B x C x H x W activation.

    Returns a 1 x H x W heatmap, normalised to 0 to 1.
    """
    if activations.dim() != 4:
        raise ValueError(f"Expected 4D spatial tensors, got {tuple(activations.shape)}")
    _, channels, height, width = activations.shape
    flat = activations[0].reshape(channels, height * width).float()
    flat = flat - flat.mean(dim=1, keepdim=True)
    try:
        _, _, vh = torch.linalg.svd(flat, full_matrices=False)
    except RuntimeError as exc:
        raise RuntimeError(f"EigenCAM failed: SVD did not converge: {exc}") from exc
    cam = vh[0].reshape(1, 1, height, width).abs()
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def _eigencam_from_tokens(activations):
    """Build an EigenCAM heatmap from a B x N x C token activation.

    The first token is the class token. Drop it. The rest are spatial
    tokens on a square grid (196 tokens is 14x14 for ViT, 49 is 7x7).
    Returns a 1 x grid x grid heatmap, normalised to 0 to 1.
    """
    if activations.dim() != 3:
        raise ValueError(f"Expected 3D token tensors, got {tuple(activations.shape)}")
    spatial = activations[0, 1:, :].float()
    n_tokens = spatial.shape[0]
    grid = int(n_tokens ** 0.5)
    if grid * grid != n_tokens:
        raise ValueError(f"Token count {n_tokens} is not a square grid, cannot reshape to a heatmap")
    spatial = spatial - spatial.mean(dim=0, keepdim=True)
    try:
        u, _, _ = torch.linalg.svd(spatial, full_matrices=False)
    except RuntimeError as exc:
        raise RuntimeError(f"EigenCAM failed: SVD did not converge: {exc}") from exc
    cam = u[:, 0].reshape(1, 1, grid, grid).abs()
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def generate_eigencam(model, image_tensor, target_class=None, target_layer_name=None):
    """Generate an EigenCAM heatmap for one image.

    Args:
        model: a torch model. It is put in eval mode.
        image_tensor: a tensor of shape (3, 224, 224) or (1, 3, 224, 224).
        target_class: ignored. EigenCAM is class-independent. Accepted
            only so all three methods share one call shape.
        target_layer_name: name of the target layer, or None / "auto".

    Returns:
        A numpy array of shape (224, 224), float, values in 0 to 1.

    Raises:
        RuntimeError: if no activations were captured or SVD failed.
        ValueError: if the input shape or target layer is wrong.
    """
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.dim() != 4 or image_tensor.shape[1] != 3:
        raise ValueError(f"Expected (1, 3, 224, 224), got {tuple(image_tensor.shape)}")
    if image_tensor.shape[2] != 224 or image_tensor.shape[3] != 224:
        raise ValueError(f"Expected 224 x 224 input, got {tuple(image_tensor.shape[2:])}")

    model.eval()
    target = resolve_target_module(model, target_layer_name)

    captured = {}

    def forward_hook(module, inp, out):
        captured["activations"] = out.detach()

    handle = target.register_forward_hook(forward_hook)
    try:
        with torch.no_grad():
            model(image_tensor)
    finally:
        handle.remove()

    activations = captured.get("activations")
    if activations is None:
        raise RuntimeError("EigenCAM failed: no activations were captured from the target layer.")
    if activations.dim() == 4:
        cam = _eigencam_from_spatial(activations)
    elif activations.dim() == 3:
        cam = _eigencam_from_tokens(activations)
    else:
        raise ValueError(f"Target layer output has unsupported shape {tuple(activations.shape)}")
    if float(cam.max()) == 0.0:
        raise RuntimeError("EigenCAM failed: the heatmap is all zero.")
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    heatmap = cam[0, 0].detach().cpu().numpy().astype("float32")
    heatmap = heatmap - heatmap.min()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap


def predict_and_explain_eigencam(model, image_tensor, target_layer_name=None):
    """Predict one image and explain it with EigenCAM.

    EigenCAM does not use the predicted class. The prediction is still
    returned so the caller can record it next to the heatmap.
    Returns a dict with predicted_index, scores (list of floats),
    and heatmap (224 x 224 numpy array, 0 to 1).
    """
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor)
        scores = torch.softmax(logits, dim=1)[0].tolist()
    predicted = int(max(range(len(scores)), key=lambda i: scores[i]))
    heatmap = generate_eigencam(model, image_tensor, target_layer_name=target_layer_name)
    return {"predicted_index": predicted, "scores": [float(s) for s in scores], "heatmap": heatmap}
