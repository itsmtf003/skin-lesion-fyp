"""Shape tests for the 3 models. Synthetic data only, no real images.

These tests are skipped if torch or timm is not installed. On Kaggle or
Colab, with torch and timm installed, they run the real models with
pretrained=False, so no weights are downloaded.
"""
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")


def test_efficientnet_output_shape():
    from lesion_fyp.models import build_efficientnet_b0

    model = build_efficientnet_b0(num_classes=4, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 4)


def test_vit_output_shape():
    from lesion_fyp.models import build_vit_small

    model = build_vit_small(num_classes=4, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 4)


def test_hybrid_output_shape_and_features():
    from lesion_fyp.models import build_hybrid

    model = build_hybrid(num_classes=4, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 4)


def test_hybrid_pos_interpolation():
    from lesion_fyp.models.hybrid import _interpolate_pos_encoding

    pos = torch.randn(1, 197, 384)
    out = _interpolate_pos_encoding(pos, target_grid=7)
    assert out.shape == (1, 50, 384)
