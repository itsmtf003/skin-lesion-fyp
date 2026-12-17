"""Computational profiling: parameters, GFLOPs, and inference latency.

Report for every model, on the same input size (224 x 224, batch 1):
- Parameters, in Millions.
- GFLOPs, from thop when it is installed. If thop is missing, GFLOPs is
  None and the report says so. It is never guessed.
- Inference latency, mean plus/minus standard deviation, in ms per image,
  batch 1, on a named device (GPU model or CPU name).

How to run it (from research/):
  python -m lesion_fyp.cli profile --model hybrid_efficientnet_vit
  python -m lesion_fyp.cli profile --model efficientnet_b0 --device cuda --repeats 100

Latency is measured after a warmup, with no gradients, in eval mode.
The first run on a new GPU can be slow while kernels load. Warmup runs
are not counted. Report the device name with every latency number.
"""
import json
import statistics
import time
from pathlib import Path


def count_parameters(model):
    """Count trainable parameters. Returns (total, trainable) as ints.

    Uses torch if the model has parameters(). No thop needed.
    """
    total = 0
    trainable = 0
    for param in model.parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
    return total, trainable


def count_gflops(model, input_shape=(1, 3, 224, 224), device="cpu"):
    """Count GFLOPs with thop. Returns (gflops, method) or (None, reason).

    method is "thop" when thop ran, else a short reason string.
    thop counts multiply-adds as 2 FLOPs. If thop is missing, this
    returns None and says so. It never guesses a number.
    """
    try:
        from thop import profile as thop_profile
    except ImportError:
        return None, "thop is not installed (pip install thop)"
    try:
        import torch
    except ImportError:
        return None, "torch is not installed"
    try:
        dummy = torch.zeros(input_shape, device=device)
        macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
        return macs * 2.0 / 1e9, "thop"
    except Exception as exc:
        return None, f"thop failed: {exc}"


def benchmark_latency(model, input_shape=(1, 3, 224, 224), device="cpu", warmup=10, repeats=50):
    """Measure inference latency, batch 1. Returns a dict.

    Runs warmup passes first (not counted), then repeats timed passes.
    Reports mean and standard deviation in ms per image, plus min and max.
    Uses CUDA events on GPU and wall time on CPU.
    """
    import torch

    model.eval()
    dummy = torch.zeros(input_shape, device=device)
    with torch.no_grad():
        for _ in range(int(warmup)):
            model(dummy)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            times = []
            for _ in range(int(repeats)):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                model(dummy)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
        else:
            times = []
            for _ in range(int(repeats)):
                start = time.perf_counter()
                model(dummy)
                times.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": statistics.mean(times) if times else 0.0,
        "std_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_ms": min(times) if times else 0.0,
        "max_ms": max(times) if times else 0.0,
        "n": len(times),
        "warmup": int(warmup),
        "batch_size": 1,
    }


def device_name(device="cpu"):
    """Name the device for the report. GPU model, or CPU platform string."""
    try:
        import torch

        if device == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    import platform

    return f"CPU ({platform.processor() or platform.machine()})"


def profile_model(model, input_shape=(1, 3, 224, 224), device="cpu", warmup=10, repeats=50, model_name=""):
    """Profile one model. Returns a dict with params, GFLOPs, latency.

    GFLOPs is None with a reason when thop is missing or fails.
    Latency is mean plus/minus SD ms per image, batch 1.
    """
    total_params, trainable_params = count_parameters(model)
    gflops, gflops_method = count_gflops(model, input_shape=input_shape, device=device)
    latency = benchmark_latency(model, input_shape=input_shape, device=device, warmup=warmup, repeats=repeats)
    return {
        "model": model_name,
        "input_shape": list(input_shape),
        "device": device_name(device),
        "parameters_total": total_params,
        "parameters_trainable": trainable_params,
        "parameters_millions": round(total_params / 1e6, 3),
        "parameters_trainable_millions": round(trainable_params / 1e6, 3),
        "gflops": round(gflops, 3) if gflops is not None else None,
        "gflops_method": gflops_method,
        "latency_ms_mean": round(latency["mean_ms"], 3),
        "latency_ms_std": round(latency["std_ms"], 3),
        "latency_ms_min": round(latency["min_ms"], 3),
        "latency_ms_max": round(latency["max_ms"], 3),
        "latency_n": latency["n"],
        "latency_warmup": latency["warmup"],
        "latency_batch_size": 1,
    }


def profile_model_by_name(model_name, num_classes=4, checkpoint=None, device="cpu", warmup=10, repeats=50):
    """Build a model by name, load a checkpoint if given, and profile it.

    model_name: efficientnet_b0, vit_small, or hybrid_efficientnet_vit.
    checkpoint: path to best.pt, or None for pretrained weights.
    Returns the profile dict.
    """
    import torch

    from ..models import build_efficientnet_b0, build_hybrid, build_vit_small

    builders = {
        "efficientnet_b0": build_efficientnet_b0,
        "vit_small": build_vit_small,
        "hybrid_efficientnet_vit": build_hybrid,
    }
    if model_name not in builders:
        raise ValueError(f"Unknown model {model_name!r}. Use one of {list(builders)}.")
    if checkpoint:
        model = builders[model_name](num_classes=num_classes, pretrained=False)
        payload = torch.load(checkpoint, map_location=device)
        state = payload.get("model_state", payload)
        model.load_state_dict(state)
    else:
        model = builders[model_name](num_classes=num_classes, pretrained=True)
    model = model.to(device)
    model.eval()
    return profile_model(
        model, device=device, warmup=warmup, repeats=repeats, model_name=model_name
    )


def write_profile_report(profile, out_path):
    """Write a profile dict as JSON. Returns the path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    return str(out_path)
