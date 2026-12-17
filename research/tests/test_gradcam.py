"""Grad-CAM smoke tests. Synthetic data only, no real images.

Skipped if torch or timm is not installed. On Kaggle or Colab, the
tests run the real models with pretrained=False, so no weights download.
The tiny CNN test checks the core Grad-CAM math on any machine with torch.
"""
import pytest

torch = pytest.importorskip("torch")


class TinyCNN(torch.nn.Module):
    """A tiny 2-layer CNN, just enough to test Grad-CAM hooks."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = torch.nn.ReLU()
        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.head = torch.nn.Linear(8, 3)

    def forward(self, x):
        x = self.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.head(x)


def test_gradcam_tiny_cnn_shape_range_nonzero():
    from lesion_fyp.explainability.gradcam import generate_gradcam

    model = TinyCNN()
    model.eval()
    image = torch.randn(1, 3, 224, 224)
    heatmap = generate_gradcam(model, image, target_class=1, target_layer_name="conv")
    assert heatmap.shape == (224, 224)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0
    assert float(heatmap.max()) > 0.0


def test_gradcam_wrong_shape_raises():
    from lesion_fyp.explainability.gradcam import generate_gradcam

    model = TinyCNN()
    with pytest.raises(ValueError):
        generate_gradcam(model, torch.randn(1, 3, 100, 100), target_class=0, target_layer_name="conv")


def test_gradcam_bad_class_raises():
    from lesion_fyp.explainability.gradcam import generate_gradcam

    model = TinyCNN()
    with pytest.raises(ValueError):
        generate_gradcam(model, torch.randn(1, 3, 224, 224), target_class=5, target_layer_name="conv")


def test_efficientnet_gradcam():
    timm = pytest.importorskip("timm")
    from lesion_fyp.explainability.gradcam import generate_gradcam
    from lesion_fyp.models import build_efficientnet_b0

    model = build_efficientnet_b0(num_classes=4, pretrained=False)
    heatmap = generate_gradcam(model, torch.randn(1, 3, 224, 224), target_class=0)
    assert heatmap.shape == (224, 224)
    assert float(heatmap.max()) <= 1.0


def test_vit_gradcam():
    timm = pytest.importorskip("timm")
    from lesion_fyp.explainability.gradcam import generate_gradcam
    from lesion_fyp.models import build_vit_small

    model = build_vit_small(num_classes=4, pretrained=False)
    heatmap = generate_gradcam(model, torch.randn(1, 3, 224, 224), target_class=0)
    assert heatmap.shape == (224, 224)
    assert float(heatmap.max()) <= 1.0


def test_hybrid_gradcam():
    timm = pytest.importorskip("timm")
    from lesion_fyp.explainability.gradcam import generate_gradcam
    from lesion_fyp.models import build_hybrid

    model = build_hybrid(num_classes=4, pretrained=False)
    heatmap = generate_gradcam(model, torch.randn(1, 3, 224, 224), target_class=0)
    assert heatmap.shape == (224, 224)
    assert float(heatmap.max()) <= 1.0
