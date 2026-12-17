"""Grad-CAM++: second-order gradient weighting of the same target layers.

Grad-CAM++ improves on Grad-CAM when an image has more than one
important region. Grad-CAM weights each channel by the average gradient.
Grad-CAM++ weights each pixel of each channel by a per-pixel alpha that
comes from second- and third-order gradients, then keeps only the
positive part of the first-order gradient.

How it works, in simple words:
1. Run the image through the model and keep the target layer output.
2. Take the score for the target class and run it backwards three times,
   to get first-, second-, and third-order gradients at the target layer.
3. For each channel and each pixel, alpha = grad2 / (2 * grad2 + sum(A * grad3)).
4. Channel weight = sum over pixels of alpha * relu(grad1).
5. Heatmap = relu(sum of weight * activation over channels), normalised to 0 to 1.

Target layers are the same as Grad-CAM (see gradcam.py):
- EfficientNet-B0: conv_head. ViT-Small: blocks[-1].norm1.
- Hybrid: refinement[0].
The same image, cohort, and threshold policy (0.5 primary, 0.3 and 0.7
sensitivity) apply, so Grad-CAM++ results compare directly with Grad-CAM
and EigenCAM. The centred-disc baseline is reported next to every IoU.

This file uses forward hooks and autograd only, with torch. It does not
depend on pytorch-grad-cam, so it stays consistent with gradcam.py.
"""
import torch
import torch.nn.functional as F

from .gradcam import resolve_target_module

_EPS = 1e-7


def _cam_plus_from_spatial(activations, grad1, grad2, grad3):
    """Build a Grad-CAM++ heatmap from B x C x H x W tensors.

    Returns a 1 x H x W heatmap, normalised to 0 to 1.
    """
    if activations.dim() != 4:
        raise ValueError(f"Expected 4D spatial tensors, got {tuple(activations.shape)}")
    # Sum of A * grad3 over the spatial dims, kept per channel.
    sum_a_grad3 = (activations * grad3).sum(dim=(2, 3), keepdim=True)
    alpha = grad2 / (2.0 * grad2 + sum_a_grad3 + _EPS)
    weights = (alpha * F.relu(grad1)).sum(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def _cam_plus_from_tokens(activations, grad1, grad2, grad3):
    """Build a Grad-CAM++ heatmap from B x N x C token tensors.

    The first token is the class token. Drop it. The rest are spatial
    tokens on a square grid (196 tokens is 14x14 for ViT, 49 is 7x7).
    Returns a 1 x grid x grid heatmap, normalised to 0 to 1.
    """
    if activations.dim() != 3:
        raise ValueError(f"Expected 3D token tensors, got {tuple(activations.shape)}")
    spatial_act = activations[:, 1:, :]
    spatial_g1 = grad1[:, 1:, :]
    spatial_g2 = grad2[:, 1:, :]
    spatial_g3 = grad3[:, 1:, :]
    n_tokens = spatial_act.shape[1]
    grid = int(n_tokens ** 0.5)
    if grid * grid != n_tokens:
        raise ValueError(f"Token count {n_tokens} is not a square grid, cannot reshape to a heatmap")
    sum_a_grad3 = (spatial_act * spatial_g3).sum(dim=1, keepdim=True)
    alpha = spatial_g2 / (2.0 * spatial_g2 + sum_a_grad3 + _EPS)
    weights = (alpha * F.relu(spatial_g1)).sum(dim=1, keepdim=True)
    cam = (weights * spatial_act).sum(dim=2)
    cam = F.relu(cam)
    cam = cam.reshape(1, 1, grid, grid)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def generate_gradcam_plus(model, image_tensor, target_class, target_layer_name=None):
    """Generate a Grad-CAM++ heatmap for one image.

    Args:
        model: a torch model. It is put in eval mode.
        image_tensor: a tensor of shape (3, 224, 224) or (1, 3, 224, 224).
        target_class: int, 0 to 3 (melanoma, nevus, basal cell carcinoma,
            benign keratosis).
        target_layer_name: name of the target layer, or None / "auto".

    Returns:
        A numpy array of shape (224, 224), float, values in 0 to 1.

    Raises:
        RuntimeError: if a gradient is missing, non-finite, or all zero.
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

    handle = target.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            x = image_tensor.clone().detach().requires_grad_(True)
            logits = model(x)
            if logits.dim() != 2 or logits.shape[0] != 1:
                raise ValueError(f"Expected (1, num_classes) logits, got {tuple(logits.shape)}")
            if int(target_class) >= logits.shape[1]:
                raise ValueError(f"target_class {target_class} is outside the {logits.shape[1]} model classes")
            score = logits[0, int(target_class)]
            activations = captured.get("activations")
            if activations is None:
                raise RuntimeError("Grad-CAM++ failed: no activations were captured from the target layer.")
            grad1 = torch.autograd.grad(score, activations, create_graph=True)[0]
            grad2 = torch.autograd.grad(grad1.sum(), activations, create_graph=True, retain_graph=True)[0]
            grad3 = torch.autograd.grad(grad2.sum(), activations, retain_graph=True)[0]
    finally:
        handle.remove()

    for name, grad in (("first-order", grad1), ("second-order", grad2), ("third-order", grad3)):
        if grad is None:
            raise RuntimeError(f"Grad-CAM++ failed: {name} gradient is missing at the target layer.")
        if not torch.isfinite(grad).all():
            raise RuntimeError(f"Grad-CAM++ failed: {name} gradient contains non-finite values.")
    if float(grad1.abs().max()) == 0.0:
        raise RuntimeError(
            "Grad-CAM++ failed: gradient is all zero at the target layer. "
            "The heatmap would be flat."
        )
    if activations.dim() == 4:
        cam = _cam_plus_from_spatial(activations, grad1, grad2, grad3)
    elif activations.dim() == 3:
        cam = _cam_plus_from_tokens(activations, grad1, grad2, grad3)
    else:
        raise ValueError(f"Target layer output has unsupported shape {tuple(activations.shape)}")
    if float(cam.max()) == 0.0:
        raise RuntimeError("Grad-CAM++ failed: the heatmap is all zero. No channel had a positive weight.")
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    heatmap = cam[0, 0].detach().cpu().numpy().astype("float32")
    heatmap = heatmap - heatmap.min()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap


def predict_and_explain_plus(model, image_tensor, target_layer_name=None):
    """Predict one image and explain it with Grad-CAM++ for the predicted class.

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
    heatmap = generate_gradcam_plus(model, image_tensor, predicted, target_layer_name)
    return {"predicted_index": predicted, "scores": [float(s) for s in scores], "heatmap": heatmap}
