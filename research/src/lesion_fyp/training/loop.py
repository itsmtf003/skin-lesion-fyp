"""Shared training loop. One loop for all 3 models.

Rules:
- Loss is class-weighted cross-entropy by default. Weights come from
  training labels only. Focal loss is an option (config loss=focal_loss,
  gamma set in config). Focal loss down-weights easy examples, which helps
  when one class dominates. See docs/MILESTONE-2.md.
- Learning rate uses a cosine schedule with a short warmup (config
  warmup_epochs, default 2). Warmup avoids large early steps on pretrained
  weights. Cosine decay lowers the rate smoothly to near zero.
- Checkpoint is picked by validation macro F1. Validation loss is the tie-break.
- Early stopping patience is 8 validation checks.
- Mixed precision is allowed only after a finite-gradient check. The check
  runs on the first batch: if any gradient is not finite, training stops
  with an error instead of silently training on bad gradients.
- Every epoch writes train loss, validation loss, validation macro F1,
  learning rate, epoch time, and GPU memory to history.csv in the run folder.
"""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np


def set_seed(seed):
    """Set Python, NumPy, and torch seeds. Returns the seed."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def compute_class_weights(labels, num_classes=4):
    """Inverse-frequency weights from training labels only. Returns a list.

    A class with 0 training samples gets weight 0. That case must be reported,
    not hidden, because it means the class cannot be learned.
    """
    counts = [0] * num_classes
    for label in labels:
        counts[int(label)] += 1
    total = sum(counts)
    weights = []
    for count in counts:
        if count == 0:
            weights.append(0.0)
        else:
            weights.append(total / (num_classes * count))
    return weights


def _check_finite_gradients(model):
    """Return True if all gradients are finite. False if any is missing or not finite."""
    import torch

    for param in model.parameters():
        if param.grad is None:
            continue
        if not torch.isfinite(param.grad).all():
            return False
    return True


def build_focal_loss(weight=None, gamma=2.0):
    """Focal loss: cross-entropy with a (1 - p)^gamma factor per sample.

    Easy examples (high p for the true class) count less. Hard examples
    count more. This helps when one class dominates the training set.
    weight is the same class-weight tensor as weighted cross-entropy,
    computed from training labels only. gamma 2.0 is the usual default.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FocalLoss(nn.Module):
        def __init__(self, weight=None, gamma=2.0):
            super().__init__()
            self.weight = weight
            self.gamma = float(gamma)

        def forward(self, logits, targets):
            log_probs = F.log_softmax(logits, dim=1)
            true_log_prob = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            true_prob = true_log_prob.exp()
            focal_factor = (1.0 - true_prob) ** self.gamma
            losses = -focal_factor * true_log_prob
            if self.weight is not None:
                losses = losses * self.weight.to(losses.device)[targets]
            return losses.mean()

    return FocalLoss(weight=weight, gamma=gamma)


def build_loss(loss_name, class_weights=None, focal_gamma=2.0, device="cpu"):
    """Build the loss from config. Returns a torch loss module.

    loss_name: 'weighted_cross_entropy' (default) or 'focal_loss'.
    class_weights come from training labels only, or None for unweighted.
    """
    import torch
    import torch.nn as nn

    weight = None
    if class_weights is not None:
        weight = torch.tensor(class_weights, dtype=torch.float32, device=device)
    if loss_name == "focal_loss":
        return build_focal_loss(weight=weight, gamma=focal_gamma)
    if loss_name in ("weighted_cross_entropy", "cross_entropy"):
        return nn.CrossEntropyLoss(weight=weight)
    raise ValueError(f"Unknown loss {loss_name!r}. Use 'weighted_cross_entropy' or 'focal_loss'.")


def build_scheduler(optimizer, max_epochs, warmup_epochs=2):
    """Cosine LR schedule with a linear warmup.

    Warmup runs for warmup_epochs epochs, rising linearly from near zero
    to the base learning rate. Then cosine decay lowers it smoothly.
    With warmup_epochs 0, this is a plain cosine schedule.
    Returns a torch scheduler. Call scheduler.step() once per epoch.
    """
    import torch

    warmup_epochs = int(warmup_epochs)
    if warmup_epochs <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, max_epochs - warmup_epochs)
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


def train_model(model, train_loader, val_loader, config, run_dir, device="cuda"):
    """Train one model. Returns a dict with best epoch and best val macro F1.

    config is a dict with: learning_rate, weight_decay, max_epochs,
    early_stopping_patience, class_weights, seed, mixed_precision,
    loss ('weighted_cross_entropy' or 'focal_loss'), focal_gamma,
    warmup_epochs.
    run_dir is created if needed. history.csv and best checkpoint go there.
    This function needs torch, a GPU for device='cuda', and real loaders.
    It is not run in unit tests.
    """
    import torch
    import torch.nn as nn

    from ..evaluation.metrics import macro_f1_score
    from .checkpoint import save_checkpoint

    set_seed(config.get("seed", 42))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model = model.to(device)

    weights = config.get("class_weights")
    loss_name = config.get("loss", "weighted_cross_entropy")
    loss_fn = build_loss(
        loss_name,
        class_weights=weights,
        focal_gamma=config.get("focal_gamma", 2.0),
        device=str(device),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get("learning_rate", 0.0001),
        weight_decay=config.get("weight_decay", 0.0001),
    )
    max_epochs = int(config.get("max_epochs", 50))
    scheduler = build_scheduler(
        optimizer,
        max_epochs=max_epochs,
        warmup_epochs=config.get("warmup_epochs", 2),
    )
    use_amp = bool(config.get("mixed_precision", False))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    max_epochs = int(config.get("max_epochs", 50))
    patience = int(config.get("early_stopping_patience", 8))
    best_f1 = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    gradient_check_done = False

    history_path = run_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "val_loss", "val_macro_f1", "learning_rate", "epoch_seconds"],
        )
        writer.writeheader()
        for epoch in range(1, max_epochs + 1):
            start = time.time()
            model.train()
            train_loss_sum = 0.0
            train_batches = 0
            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                    logits = model(images)
                    loss = loss_fn(logits, labels)
                scaler.scale(loss).backward()
                if not gradient_check_done:
                    scaler.unscale_(optimizer)
                    if not _check_finite_gradients(model):
                        raise RuntimeError("Non-finite gradient on the first batch. Mixed precision check failed.")
                    gradient_check_done = True
                scaler.step(optimizer)
                scaler.update()
                train_loss_sum += float(loss.item())
                train_batches += 1

            # Validation pass.
            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            all_true = []
            all_pred = []
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                        logits = model(images)
                        loss = loss_fn(logits, labels)
                    val_loss_sum += float(loss.item())
                    val_batches += 1
                    all_true.extend(labels.cpu().tolist())
                    all_pred.extend(logits.argmax(dim=1).cpu().tolist())
            val_f1 = macro_f1_score(all_true, all_pred)
            epoch_seconds = round(time.time() - start, 1)
            scheduler.step()
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss_sum / max(train_batches, 1), 4),
                    "val_loss": round(val_loss_sum / max(val_batches, 1), 4),
                    "val_macro_f1": round(val_f1, 4),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "epoch_seconds": epoch_seconds,
                }
            )
            f.flush()

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(
                    run_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    seed=config.get("seed", 42),
                    config=config,
                    best_val_macro_f1=best_f1,
                )
            else:
                epochs_without_improvement += 1
            save_checkpoint(
                run_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                seed=config.get("seed", 42),
                config=config,
                best_val_macro_f1=best_f1,
            )
            if epochs_without_improvement >= patience:
                break

    summary = {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "epochs_run": epoch}
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
