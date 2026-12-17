"""E01 baseline: EfficientNet-B0 only.

Pretrained weights come from timm (ImageNet). The classification head is
replaced with a 4-class head. Input B x 3 x 224 x 224, output B x 4 logits.
"""
import torch.nn as nn


def build_efficientnet_b0(num_classes=4, pretrained=True):
    """Build EfficientNet-B0 with a 4-class head. Returns a timm model."""
    import timm

    model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=num_classes)
    return model


class EfficientNetClassifier(nn.Module):
    """Thin wrapper, kept so the 3 models share one call shape."""

    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.model = build_efficientnet_b0(num_classes=num_classes, pretrained=pretrained)

    def forward(self, x):
        assert x.dim() == 4 and x.shape[1] == 3, f"Expected B x 3 x H x W, got {tuple(x.shape)}"
        out = self.model(x)
        assert out.shape[1] == self.num_classes, f"Expected B x {self.num_classes} logits, got {tuple(out.shape)}"
        return out
