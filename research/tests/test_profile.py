"""Profiling tests. Synthetic model only, no real data.

Skipped if torch is not installed. count_parameters uses the model's
own parameter list, so it needs no thop. The GFLOPs test checks the
honest fallback: with thop missing, GFLOPs is None with a reason.
"""
import pytest

torch = pytest.importorskip("torch")

from lesion_fyp.evaluation.profile import count_gflops, count_parameters, profile_model


class TinyNet(torch.nn.Module):
    """A tiny net with a known parameter count: 3*4 + 4 + 4*2 + 2 = 26."""

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(3, 4)
        self.fc2 = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def test_count_parameters_known_answer():
    model = TinyNet()
    total, trainable = count_parameters(model)
    assert total == 26
    assert trainable == 26


def test_count_parameters_frozen_excluded_from_trainable():
    model = TinyNet()
    for param in model.fc1.parameters():
        param.requires_grad = False
    total, trainable = count_parameters(model)
    assert total == 26
    assert trainable == 10  # fc2 only: 4*2 + 2


def test_gflops_without_thop_is_none_with_reason():
    try:
        import thop  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("thop is installed, so the missing-thop fallback is not tested")
    model = TinyNet()
    gflops, method = count_gflops(model, input_shape=(1, 3), device="cpu")
    assert gflops is None
    assert "thop" in method


def test_profile_model_reports_params_and_latency():
    model = TinyNet()
    profile = profile_model(model, input_shape=(1, 3), device="cpu", warmup=2, repeats=5, model_name="tiny")
    assert profile["parameters_total"] == 26
    # profile_model rounds millions to 3 decimals, so 26 parameters
    # report as 0.0 M. Check the value to that rounding, not to full
    # precision: the exact count is checked on the line above.
    assert profile["parameters_millions"] == pytest.approx(26 / 1e6, abs=0.001)
    assert profile["latency_ms_mean"] >= 0.0
    assert profile["latency_n"] == 5
    assert profile["latency_batch_size"] == 1
    assert profile["device"].startswith("CPU")
