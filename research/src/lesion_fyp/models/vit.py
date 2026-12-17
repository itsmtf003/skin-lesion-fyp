"""E02 baseline: ViT-Small only.

Pretrained weights come from timm (ImageNet). Patch size 16, input 224 x 224.
Input B x 3 x 224 x 224, output B x 4 logits.
"""
import torch.nn as nn


def build_vit_small(num_classes=4, pretrained=True):
    """Build ViT-Small patch16 224 with a 4-class head. Returns a timm model."""
    import timm

    model = timm.create_model("vit_small_patch16_224", pretrained=pretrained, num_classes=num_classes)
    return model


class ViTClassifier(nn.Module):
    """Thin wrapper, kept so the 3 models share one call shape."""

    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.model = build_vit_small(num_classes=num_classes, pretrained=pretrained)

    def forward(self, x):
        assert x.dim() == 4 and x.shape[1] == 3, f"Expected B x 3 x H x W, got {tuple(x.shape)}"
        out = self.model(x)
        assert out.shape[1] == self.num_classes, f"Expected B x {self.num_classes} logits, got {tuple(out.shape)}"
        return out
