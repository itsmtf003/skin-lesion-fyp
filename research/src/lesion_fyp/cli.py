"""Command line interface: audit, split, train, evaluate, export, explain, profile.

Run from research/:
  python -m lesion_fyp.cli audit --manifest data/manifest.csv --report artifacts/audit_report.json
  python -m lesion_fyp.cli split --manifest data/manifest.csv --out data/split_manifest.csv
  python -m lesion_fyp.cli train --config configs/efficientnet.yaml --seed 42
  python -m lesion_fyp.cli evaluate --config configs/eval.yaml --run artifacts/runs/E01-efficientnet-seed42
  python -m lesion_fyp.cli export --run artifacts/runs/E03-hybrid-seed42 --out artifacts/exports
  python -m lesion_fyp.cli explain --manifest data/split_manifest.csv --model hybrid_efficientnet_vit --run artifacts/runs/E03-hybrid-seed42 --out artifacts/explain/E03-hybrid-seed42
  python -m lesion_fyp.cli explain-demo
  python -m lesion_fyp.cli profile --model hybrid_efficientnet_vit
  python -m lesion_fyp.cli figures --run artifacts/runs/E03-hybrid-seed42 --out artifacts/figures

train, evaluate, and explain need torch, timm, and real data. They fail
with a clear message if those are missing, instead of pretending to run.
explain-demo needs torch and timm only. It uses a synthetic demo image,
clearly labelled, so a teacher can see the code run without a dataset.
profile needs torch and timm. GFLOPs need thop; if thop is missing the
profile says so and still reports parameters and latency.
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def _load_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required. pip install PyYAML") from exc
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cmd_audit(args):
    from .data.audit import audit_manifest

    report = audit_manifest(args.manifest, report_path=args.report)
    print(f"Audit: {report['total_rows']} rows, images ok {report['images_ok']}, masks ok {report['masks_ok']}")
    print(f"Images failed: {len(report['images_failed'])}, bad labels: {len(report['bad_labels'])}, "
          f"duplicate id conflicts: {len(report['duplicate_id_conflicts'])}, bad masks: {len(report['masks_bad'])}")
    print(f"Masks missing (excluded from IoU only): {len(report['masks_missing'])}")
    print(f"Passed: {report['passed']}. Report: {args.report}")
    return 0 if report["passed"] else 1


def cmd_split(args):
    from .data.manifest import load_manifest
    from .data.splits import check_split_overlap, make_group_aware_split

    rows = load_manifest(args.manifest)
    split_rows, summary = make_group_aware_split(rows, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(split_rows[0].keys()) if split_rows else []
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(split_rows)
    overlap = check_split_overlap(split_rows)
    print(f"Split written: {out}")
    print(f"Summary: {json.dumps(summary, indent=2)}")
    print(f"Overlap check passed: {overlap['passed']}. Image overlap: {overlap['image_id_overlap']}, group overlap: {overlap['group_overlap']}, lesion overlap: {overlap['lesion_id_overlap']}, duplicate-file overlap: {overlap['duplicate_hash_overlap']}")
    return 0 if overlap["passed"] else 1


def cmd_train(args):
    config = _load_yaml(args.config)
    train_cfg = config.get("train", config)
    seed = args.seed if args.seed is not None else train_cfg.get("seeds", [42])[0]
    print(f"Training model {config.get('model')} with seed {seed}. Config: {args.config}")
    print("This needs torch, timm, and the frozen split manifest. If they are missing, training stops here.")
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError:
        print("ERROR: torch is not installed. Run this on Kaggle or Colab with a GPU.", file=sys.stderr)
        return 1
    # Real data loading is wired through the manifest and transforms.
    # The dataset class lives in the training path and is intentionally small:
    # it reads image_path and class_label from the frozen split manifest.
    from .data.manifest import CLASSES, load_manifest
    from .data.transforms import get_eval_transforms, get_train_transforms
    from .training.loop import compute_class_weights, set_seed, train_model

    manifest_path = Path("data/split_manifest.csv")
    if not manifest_path.exists():
        print("ERROR: data/split_manifest.csv not found. Run `audit` then `split` first.", file=sys.stderr)
        return 1
    rows = load_manifest(manifest_path)
    set_seed(seed)
    train_rows = [r for r in rows if r.get("split") == "train"]
    val_rows = [r for r in rows if r.get("split") == "val"]
    if not train_rows or not val_rows:
        print("ERROR: train or val split is empty in the manifest.", file=sys.stderr)
        return 1
    num_classes = int(config.get("num_classes", train_cfg.get("num_classes", 4)))
    labels = [CLASSES.index(r["class_label"]) for r in train_rows]
    weights = compute_class_weights(labels, num_classes=num_classes)

    from PIL import Image
    from torch.utils.data import Dataset

    class ManifestDataset(Dataset):
        def __init__(self, rows, transform, base_dir):
            self.rows = rows
            self.transform = transform
            self.base_dir = Path(base_dir)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            row = self.rows[idx]
            with Image.open(self.base_dir / row["image_path"]) as img:
                tensor = self.transform(img.convert("RGB"))
            label = CLASSES.index(row["class_label"])
            return tensor, label

    base_dir = Path("data")
    train_loader = DataLoader(
        ManifestDataset(train_rows, get_train_transforms(), base_dir),
        batch_size=int(train_cfg.get("batch_size", 16)), shuffle=True, num_workers=2,
    )
    val_loader = DataLoader(
        ManifestDataset(val_rows, get_eval_transforms(), base_dir),
        batch_size=int(train_cfg.get("batch_size", 16)), shuffle=False, num_workers=2,
    )
    model_name = config.get("model", "")
    if model_name == "efficientnet_b0":
        from .models import build_efficientnet_b0
        model = build_efficientnet_b0(num_classes=num_classes, pretrained=True)
    elif model_name == "vit_small":
        from .models import build_vit_small
        model = build_vit_small(num_classes=num_classes, pretrained=True)
    elif model_name == "hybrid_efficientnet_vit":
        from .models import build_hybrid
        model = build_hybrid(num_classes=num_classes, pretrained=True)
    else:
        print(f"ERROR: unknown model {model_name!r} in {args.config}", file=sys.stderr)
        return 1
    run_dir = Path("artifacts/runs") / f"{config.get('model')}-seed{seed}"
    run_config = {
        "model": model_name,
        "num_classes": num_classes,
        "seed": seed,
        "learning_rate": train_cfg.get("learning_rate", 0.0001),
        "weight_decay": train_cfg.get("weight_decay", 0.0001),
        "max_epochs": train_cfg.get("max_epochs", 50),
        "early_stopping_patience": train_cfg.get("early_stopping_patience", 8),
        "loss": train_cfg.get("loss", "weighted_cross_entropy"),
        "focal_gamma": train_cfg.get("focal_gamma", 2.0),
        "scheduler": train_cfg.get("scheduler", "cosine_with_warmup"),
        "warmup_epochs": train_cfg.get("warmup_epochs", 2),
        "class_weights": weights,
        "mixed_precision": train_cfg.get("mixed_precision", True),
        "source_config": str(args.config),
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}. Run folder: {run_dir}")
    summary = train_model(model, train_loader, val_loader, run_config, run_dir, device=device)
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)
    print(f"Done. Best val macro F1: {summary['best_val_macro_f1']} at epoch {summary['best_epoch']}.")
    return 0


def cmd_evaluate(args):
    config = _load_yaml(args.config)
    print(f"Evaluating run {args.run} on the {config.get('split', 'test')} split, once.")
    print("This needs torch and the run checkpoint. No results are invented here.")
    run_dir = Path(args.run)
    if not (run_dir / "best.pt").exists():
        print(f"ERROR: no best checkpoint in {run_dir}. Train first.", file=sys.stderr)
        return 1
    # Full test evaluation runs through inference.predict_image per image
    # in the frozen test split, then aggregates with evaluation.metrics.
    # It is wired here at the file level; the per-image loop runs on Kaggle/Colab.
    from .data.manifest import CLASSES, load_manifest
    from .evaluation.metrics import classification_report_dict, confusion_matrix_list
    from .inference import load_model_bundle, predict_image

    manifest_path = Path("data/split_manifest.csv")
    if not manifest_path.exists():
        print("ERROR: data/split_manifest.csv not found.", file=sys.stderr)
        return 1
    rows = [r for r in load_manifest(manifest_path) if r.get("split") == config.get("split", "test")]
    model, bundle_info = load_model_bundle(run_dir, device="cpu")
    classes = CLASSES
    num_classes = int(config.get("num_classes", bundle_info.get("num_classes", len(CLASSES))))
    y_true, y_pred = [], []
    per_image = []
    for row in rows:
        result = predict_image(model, Path("data") / row["image_path"], device="cpu")
        y_true.append(classes.index(row["class_label"]))
        y_pred.append(result["predicted_index"])
        per_image.append({"image_id": row["image_id"], "true": row["class_label"], "pred": result["predicted_class"], "scores": result["scores"]})
    report = classification_report_dict(y_true, y_pred, num_classes=num_classes)
    report["confusion_matrix"] = confusion_matrix_list(y_true, y_pred, num_classes=num_classes)
    out_path = run_dir / "test_metrics.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with (run_dir / "test_predictions.json").open("w", encoding="utf-8") as f:
        json.dump(per_image, f, indent=2)
    print(f"Test metrics: {json.dumps(report, indent=2)}")
    print(f"Saved: {out_path}")
    return 0


def cmd_explain(args):
    import json as _json

    try:
        from .explainability.evaluate import evaluate_cohort_run
        from .explainability.interface import XAI_METHODS
    except ImportError as exc:
        print(f"ERROR: cannot load the explainability code: {exc}", file=sys.stderr)
        return 1
    methods = tuple(args.methods) if args.methods else XAI_METHODS
    try:
        summary = evaluate_cohort_run(
            args.manifest, args.model, args.run, args.out,
            split=args.split, device=args.device, limit=args.limit, methods=methods,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (ImportError, RuntimeError, ValueError) as exc:
        print(f"ERROR: explain failed: {exc}", file=sys.stderr)
        return 1
    print(f"Explain done for {args.model}. Valid annotated images: {summary['n']} of {summary['n_total_rows']}. Excluded: {summary['n_excluded']}.")
    for method, method_summary in summary["per_method"].items():
        print(f"{method}: mean IoU at 0.5: {method_summary['overall_mean_iou_0.5']:.3f}. "
              f"Centred-disc baseline: {method_summary['disc_baseline_mean_iou']:.3f}. "
              f"Per class: {_json.dumps(method_summary['per_class_mean_iou_0.5'])}")
    print(f"Per-image CSV: {Path(args.out) / 'per_image_iou.csv'}")
    print(f"Summary JSON: {Path(args.out) / 'summary.json'}")
    print("This is a research score on real masks. It is not a diagnosis.")
    return 0


def cmd_profile(args):
    try:
        from .evaluation.profile import profile_model_by_name, write_profile_report
    except ImportError as exc:
        print(f"ERROR: cannot load the profiling code: {exc}", file=sys.stderr)
        return 1
    try:
        import torch
    except ImportError:
        print("ERROR: torch is not installed. Run this on Kaggle or Colab.", file=sys.stderr)
        return 1
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA was asked for but is not available. Using CPU.", file=sys.stderr)
        device = "cpu"
    try:
        profile = profile_model_by_name(
            args.model,
            num_classes=args.num_classes,
            checkpoint=args.checkpoint,
            device=device,
            warmup=args.warmup,
            repeats=args.repeats,
        )
    except (ImportError, RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: profile failed: {exc}", file=sys.stderr)
        return 1
    out_path = write_profile_report(profile, Path(args.out) / f"profile_{args.model}.json") if args.out else None
    print(f"Model: {args.model} on {profile['device']}")
    print(f"Parameters: {profile['parameters_millions']} M total, {profile['parameters_trainable_millions']} M trainable")
    if profile["gflops"] is not None:
        print(f"GFLOPs: {profile['gflops']} ({profile['gflops_method']})")
    else:
        print(f"GFLOPs: not measured. {profile['gflops_method']}")
    print(f"Latency (batch 1): {profile['latency_ms_mean']} +- {profile['latency_ms_std']} ms per image "
          f"(n={profile['latency_n']}, warmup={profile['latency_warmup']})")
    if out_path:
        print(f"Saved: {out_path}")
    return 0


def cmd_figures(args):
    from .figures import build_all_figures

    run_dirs = [Path(r) for r in args.run]
    for run_dir in run_dirs:
        if not run_dir.exists():
            print(f"ERROR: run folder not found: {run_dir}", file=sys.stderr)
            return 1
    explain_dirs = [Path(e) for e in args.explain] if args.explain else None
    profile_dir = Path(args.profile_dir) if args.profile_dir else None
    manifest = Path(args.manifest) if args.manifest else None
    report = build_all_figures(
        run_dirs,
        Path(args.out),
        explain_dirs=explain_dirs,
        profile_dir=profile_dir,
        manifest=manifest,
        demo=args.demo,
    )
    made = 0
    for name, entry in report.items():
        if entry["status"] == "made":
            made += 1
            print(f"Made {name}:")
            for path in entry["paths"]:
                print(f"  {path}")
        else:
            print(f"Skipped {name}: {entry['reason']}")
    print(f"Figures: {made} made, {len(report) - made} skipped. Output: {args.out}")
    if args.demo:
        print("These are DEMO figures from synthetic data. They are not real results.")
    if made == 0:
        print("ERROR: no figures could be made from these inputs.", file=sys.stderr)
        return 1
    return 0


def cmd_explain_demo(args):
    import runpy

    script = Path(__file__).resolve().parents[2] / "scripts" / "demo_milestone3.py"
    if not script.exists():
        print(f"ERROR: demo script not found: {script}", file=sys.stderr)
        return 1
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def cmd_export(args):
    run_dir = Path(args.run)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = ["config.json", "test_metrics.json", "summary.json", "history.csv"]
    copied = []
    for name in files:
        src = run_dir / name
        if src.exists():
            import shutil
            shutil.copy2(src, out_dir / name)
            copied.append(name)
    print(f"Exported {copied} from {run_dir} to {out_dir}.")
    print("Grad-CAM and IoU exports are in the explain output folder, not here.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lesion_fyp.cli", description="Skin lesion FYP CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("audit", help="Audit the manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--report", required=True)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("split", help="Build the frozen group-aware split")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("train", help="Train one model")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="Evaluate a run on the test split, once")
    p.add_argument("--config", required=True)
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("export", help="Export run files for a report")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("explain", help="Grad-CAM, Grad-CAM++, EigenCAM + IoU for one trained model on the annotated test cohort")
    p.add_argument("--manifest", required=True)
    p.add_argument("--model", required=True, choices=["efficientnet_b0", "vit_small", "hybrid_efficientnet_vit"])
    p.add_argument("--run", required=True, help="Run folder with config.json and best.pt")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--methods", nargs="+", default=None,
                   choices=["gradcam", "gradcam_plus", "eigencam"],
                   help="XAI methods to run. Default: all three.")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("profile", help="Profile one model: parameters (M), GFLOPs (thop), latency ms/image batch 1")
    p.add_argument("--model", required=True, choices=["efficientnet_b0", "vit_small", "hybrid_efficientnet_vit"])
    p.add_argument("--checkpoint", default=None, help="Path to best.pt, or none for pretrained weights")
    p.add_argument("--num-classes", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--out", default=None, help="Folder for profile_<model>.json. None prints only.")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("figures", help="Build thesis/paper figures from run outputs (300 DPI PNG + PDF)")
    p.add_argument("--run", nargs="+", required=True, help="Run folder(s). The first is the primary run.")
    p.add_argument("--explain", nargs="*", default=None,
                   help="Explain output folder(s), one per seed. Default: artifacts/explain/<run name>.")
    p.add_argument("--profile-dir", default=None,
                   help="Folder with profile_<model>.json files. Default: artifacts/profile.")
    p.add_argument("--manifest", default=None,
                   help="Split manifest CSV, used to find sample images for the XAI grid. Default: data/split_manifest.csv when it exists.")
    p.add_argument("--out", required=True, help="Output folder for the figures.")
    p.add_argument("--demo", action="store_true",
                   help="Inputs are teacher demo folders. Figures are labelled as demo outputs.")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("explain-demo", help="Run the synthetic teacher demo (no dataset, no checkpoint needed)")
    p.set_defaults(func=cmd_explain_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
