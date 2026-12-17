"""Multi-XAI tests: Grad-CAM++ and EigenCAM. Synthetic data only, no real images.

Skipped if torch is not installed. The tiny CNN test checks the core
math on any machine with torch. The timm model tests run on Kaggle or
Colab with pretrained=False, so no weights are downloaded.
"""
import pytest

torch = pytest.importorskip("torch")

from lesion_fyp.explainability.interface import XAI_METHODS


def test_xai_methods_registry():
    assert XAI_METHODS == ("gradcam", "gradcam_plus", "eigencam")


class TinyCNN(torch.nn.Module):
    """A tiny 2-layer CNN, just enough to test CAM hooks.

    The activation after the target conv is SiLU, not ReLU, on
    purpose: Grad-CAM++ needs second-order gradients, and a ReLU
    alone makes them zero (the score is piecewise linear in the
    conv output, so alpha is 0 and the heatmap is all zero). Real
    models have a smooth activation there too (SiLU after
    EfficientNet conv_head, GELU in the hybrid refinement).
    """

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.act = torch.nn.SiLU()
        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.head = torch.nn.Linear(8, 4)

    def forward(self, x):
        x = self.act(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.head(x)


def test_gradcam_plus_tiny_cnn_shape_range_nonzero():
    from lesion_fyp.explainability.gradcam_plus import generate_gradcam_plus

    model = TinyCNN()
    model.eval()
    image = torch.randn(1, 3, 224, 224)
    heatmap = generate_gradcam_plus(model, image, target_class=1, target_layer_name="conv")
    assert heatmap.shape == (224, 224)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0
    assert float(heatmap.max()) > 0.0


def test_gradcam_plus_bad_class_raises():
    from lesion_fyp.explainability.gradcam_plus import generate_gradcam_plus

    model = TinyCNN()
    with pytest.raises(ValueError):
        generate_gradcam_plus(model, torch.randn(1, 3, 224, 224), target_class=5, target_layer_name="conv")


def test_eigencam_tiny_cnn_shape_range_nonzero():
    from lesion_fyp.explainability.eigencam import generate_eigencam

    model = TinyCNN()
    model.eval()
    image = torch.randn(1, 3, 224, 224)
    heatmap = generate_eigencam(model, image)
    assert heatmap.shape == (224, 224)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0
    assert float(heatmap.max()) > 0.0


def test_eigencam_ignores_target_class():
    from lesion_fyp.explainability.eigencam import generate_eigencam

    model = TinyCNN()
    model.eval()
    image = torch.randn(1, 3, 224, 224)
    heatmap_a = generate_eigencam(model, image, target_class=0)
    heatmap_b = generate_eigencam(model, image, target_class=3)
    # EigenCAM is class-independent: same image gives the same heatmap.
    assert (heatmap_a == heatmap_b).all()


def test_efficientnet_all_three_methods():
    timm = pytest.importorskip("timm")
    from lesion_fyp.explainability.eigencam import generate_eigencam
    from lesion_fyp.explainability.gradcam import generate_gradcam
    from lesion_fyp.explainability.gradcam_plus import generate_gradcam_plus
    from lesion_fyp.models import build_efficientnet_b0

    # Fixed seed: a random-weight model can make Grad-CAM++ produce
    # an all-zero heatmap (the code raises for that by design), so
    # the test pins a seed known to give a nonzero heatmap.
    torch.manual_seed(0)
    model = build_efficientnet_b0(num_classes=4, pretrained=False)
    image = torch.randn(1, 3, 224, 224)
    for fn in (generate_gradcam, generate_gradcam_plus):
        heatmap = fn(model, image, target_class=0)
        assert heatmap.shape == (224, 224)
        assert float(heatmap.max()) <= 1.0
    heatmap = generate_eigencam(model, image)
    assert heatmap.shape == (224, 224)
    assert float(heatmap.max()) <= 1.0


def test_hybrid_all_three_methods():
    timm = pytest.importorskip("timm")
    from lesion_fyp.explainability.eigencam import generate_eigencam
    from lesion_fyp.explainability.gradcam import generate_gradcam
    from lesion_fyp.explainability.gradcam_plus import generate_gradcam_plus
    from lesion_fyp.models import build_hybrid

    # Fixed seed: a random-weight model can make Grad-CAM++ produce
    # an all-zero heatmap (the code raises for that by design), so
    # the test pins a seed known to give a nonzero heatmap.
    torch.manual_seed(0)
    model = build_hybrid(num_classes=4, pretrained=False)
    image = torch.randn(1, 3, 224, 224)
    for fn in (generate_gradcam, generate_gradcam_plus):
        heatmap = fn(model, image, target_class=0)
        assert heatmap.shape == (224, 224)
        assert float(heatmap.max()) <= 1.0
    heatmap = generate_eigencam(model, image)
    assert heatmap.shape == (224, 224)
    assert float(heatmap.max()) <= 1.0
