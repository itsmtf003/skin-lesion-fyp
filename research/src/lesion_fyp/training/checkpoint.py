"""Checkpoints: save best and latest separately, reload, resume.

A checkpoint holds: model weights, optimizer state, epoch, seed, config,
and the best validation macro F1 so far. A resumed run continues the
schedule. It does not restart from epoch 1.
"""
from pathlib import Path


def save_checkpoint(path, model, optimizer=None, epoch=0, seed=42, config=None, best_val_macro_f1=None):
    """Save a checkpoint dict to path. Creates the parent folder if needed."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "epoch": int(epoch),
        "seed": int(seed),
        "config": config or {},
        "best_val_macro_f1": best_val_macro_f1,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    """Load a checkpoint into a model (and optimizer, if given).

    Returns the checkpoint dict, so the caller can read epoch, seed, and config.
    Raises FileNotFoundError if the file is missing. Raises a clear error if
    the weights do not match the model shape.
    """
    import torch

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    try:
        model.load_state_dict(payload["model_state"])
    except RuntimeError as exc:
        raise RuntimeError(f"Checkpoint weights do not match this model: {exc}") from exc
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return payload
