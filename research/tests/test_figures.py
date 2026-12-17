"""Figure tests. Synthetic data only, no real data, no torch."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lesion_fyp.cli import main
from lesion_fyp.figures import (
    build_all_figures,
    load_history,
    load_test_predictions,
    plot_confusion_matrix,
    plot_iou_comparison,
    plot_per_class_bars,
    plot_profiling,
    plot_roc_pr,
    plot_training_curves,
    plot_xai_grid,
    pr_curve_points,
    roc_curve_points,
    summarise_iou_across_seeds,
)


def _is_png(path):
    return Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _is_pdf(path):
    return Path(path).read_bytes()[:5] == b"%PDF-"


def _check_png_and_pdf(paths):
    assert len(paths) == 2
    png, pdf = paths
    assert png.endswith(".png") and pdf.endswith(".pdf")
    assert _is_png(png), f"{png} is not a real PNG"
    assert _is_pdf(pdf), f"{pdf} is not a real PDF"
    assert Path(png).stat().st_size > 1000
    assert Path(pdf).stat().st_size > 1000


def _write_history(run_dir, epochs=5):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_macro_f1", "learning_rate", "epoch_seconds"])
        writer.writeheader()
        for e in range(1, epochs + 1):
            writer.writerow({"epoch": e, "train_loss": round(1.0 / e, 4), "val_loss": round(1.2 / e, 4),
                             "val_macro_f1": round(0.5 + 0.08 * e, 4), "learning_rate": 0.0001, "epoch_seconds": 10})


def _write_test_metrics(run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "accuracy": 0.75,
        "macro_precision": 0.74,
        "macro_recall": 0.73,
        "macro_f1": 0.73,
        "per_class": [
            {"class": 0, "precision": 0.8, "recall": 0.7, "f1": 0.75, "support": 10},
            {"class": 1, "precision": 0.7, "recall": 0.8, "f1": 0.75, "support": 20},
            {"class": 2, "precision": 0.75, "recall": 0.6, "f1": 0.67, "support": 5},
            {"class": 3, "precision": 0.7, "recall": 0.8, "f1": 0.75, "support": 5},
        ],
        "support_total": 40,
        "confusion_matrix": [[7, 2, 1, 0], [1, 16, 2, 1], [1, 1, 3, 0], [0, 1, 0, 4]],
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return metrics


def _write_test_predictions(run_dir):
    """12 synthetic predictions. Class 0 is perfectly separated; class 3 never occurs."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, true in enumerate([0, 0, 0, 1, 1, 1, 2, 2, 2, 1, 0, 2]):
        scores = [0.1, 0.1, 0.1, 0.1]
        scores[true] = 0.9 if i % 3 else 0.4
        scores[(true + 1) % 4] = 0.3
        rows.append({"image_id": f"img_{i}", "true": ["melanoma", "nevus", "basal_cell_carcinoma", "benign_keratosis"][true],
                     "pred": ["melanoma", "nevus", "basal_cell_carcinoma", "benign_keratosis"][true], "scores": scores})
    (run_dir / "test_predictions.json").write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _explain_summary(iou_by_method, disc=0.4):
    return {
        "model": "hybrid_efficientnet_vit",
        "n": 10,
        "per_method": {
            method: {"overall_mean_iou_0.5": value, "disc_baseline_mean_iou": disc}
            for method, value in iou_by_method.items()
        },
    }


def _write_explain(explain_dir, iou_by_method):
    explain_dir = Path(explain_dir)
    explain_dir.mkdir(parents=True, exist_ok=True)
    (explain_dir / "summary.json").write_text(json.dumps(_explain_summary(iou_by_method)), encoding="utf-8")


def _write_profiles(profile_dir):
    profile_dir = Path(profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    profiles = [
        {"model": "efficientnet_b0", "parameters_millions": 5.3, "gflops": 0.8,
         "latency_ms_mean": 12.0, "latency_ms_std": 1.5, "device": "CPU (test)"},
        {"model": "hybrid_efficientnet_vit", "parameters_millions": 28.7, "gflops": None,
         "gflops_method": "thop is not installed", "latency_ms_mean": 45.0, "latency_ms_std": 3.0,
         "device": "CPU (test)"},
    ]
    for profile in profiles:
        (profile_dir / f"profile_{profile['model']}.json").write_text(json.dumps(profile), encoding="utf-8")
    return profiles


def _synthetic_sample(label="img_1"):
    rng = np.random.default_rng(42)
    original = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:224, 0:224]
    mask = (((yy - 112) ** 2 + (xx - 112) ** 2) <= 55 ** 2).astype(int)
    heat = np.clip(1.0 - ((yy - 112) ** 2 + (xx - 112) ** 2) / (2 * 60.0 ** 2), 0, 1)
    return {
        "label": label,
        "original": original,
        "mask": mask,
        "heatmaps": {"gradcam": heat, "gradcam_plus": heat * 0.9, "eigencam": None},
        "ious": {"gradcam": 0.6, "gradcam_plus": 0.5, "eigencam": None},
    }


# --- Curve maths -------------------------------------------------------


def test_roc_curve_perfect_separation_auc_one():
    _, _, auc = roc_curve_points([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert auc == pytest.approx(1.0)


def test_roc_curve_constant_scores_auc_half():
    _, _, auc = roc_curve_points([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5])
    assert auc == pytest.approx(0.5)


def test_roc_curve_no_positives_returns_none():
    assert roc_curve_points([0, 0, 0], [0.1, 0.2, 0.3]) == (None, None, None)


def test_pr_curve_perfect_average_precision_one():
    _, _, ap = pr_curve_points([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert ap == pytest.approx(1.0)


def test_pr_curve_no_positives_returns_none():
    assert pr_curve_points([0, 0], [0.1, 0.2]) == (None, None, None)


# --- Loaders -----------------------------------------------------------


def test_load_history_missing_returns_none(tmp_path):
    assert load_history(tmp_path / "nope") is None


def test_load_history_reads_synthetic_csv(tmp_path):
    _write_history(tmp_path)
    history = load_history(tmp_path)
    assert history["epoch"] == [1, 2, 3, 4, 5]
    assert history["val_macro_f1"][-1] == pytest.approx(0.9)


def test_load_test_predictions_missing_returns_none(tmp_path):
    assert load_test_predictions(tmp_path) is None


# --- Individual figures -------------------------------------------------


def test_training_curves_writes_png_and_pdf(tmp_path):
    _write_history(tmp_path)
    _check_png_and_pdf(plot_training_curves(load_history(tmp_path), tmp_path / "figs"))


def test_confusion_matrix_writes_png_and_pdf(tmp_path):
    _check_png_and_pdf(plot_confusion_matrix(_write_test_metrics(tmp_path), tmp_path / "figs"))


def test_roc_pr_writes_png_and_pdf_with_missing_class(tmp_path):
    _write_test_predictions(tmp_path)
    y_true, y_scores = load_test_predictions(tmp_path)
    # Class 3 (benign keratosis) never occurs, so it is left out of the curves.
    _check_png_and_pdf(plot_roc_pr(y_true, y_scores, tmp_path / "figs"))


def test_per_class_bars_writes_png_and_pdf(tmp_path):
    _check_png_and_pdf(plot_per_class_bars(_write_test_metrics(tmp_path), tmp_path / "figs"))


def test_iou_single_seed_no_error_bars(tmp_path):
    summary = _explain_summary({"gradcam": 0.5, "gradcam_plus": 0.45, "eigencam": 0.4})
    _check_png_and_pdf(plot_iou_comparison([summary], tmp_path / "figs"))


def test_iou_multi_seed_mean_and_std():
    summaries = [
        _explain_summary({"gradcam": 0.4, "gradcam_plus": 0.35, "eigencam": 0.3}),
        _explain_summary({"gradcam": 0.6, "gradcam_plus": 0.45, "eigencam": 0.3}),
    ]
    stats = summarise_iou_across_seeds(summaries)
    assert stats["gradcam"]["mean"] == pytest.approx(0.5)
    assert stats["gradcam"]["std"] == pytest.approx(0.1414, abs=1e-3)
    assert stats["gradcam"]["n"] == 2
    assert stats["disc_baseline"]["mean"] == pytest.approx(0.4)
    assert stats["eigencam"]["std"] == pytest.approx(0.0)


def test_iou_multi_seed_writes_png_and_pdf(tmp_path):
    summaries = [
        _explain_summary({"gradcam": 0.4, "gradcam_plus": 0.35, "eigencam": 0.3}),
        _explain_summary({"gradcam": 0.6, "gradcam_plus": 0.45, "eigencam": 0.3}),
    ]
    _check_png_and_pdf(plot_iou_comparison(summaries, tmp_path / "figs"))


def test_profiling_writes_png_and_pdf_with_missing_gflops(tmp_path):
    _check_png_and_pdf(plot_profiling(_write_profiles(tmp_path), tmp_path / "figs"))


def test_xai_grid_writes_png_and_pdf(tmp_path):
    _check_png_and_pdf(plot_xai_grid([_synthetic_sample("img_1"), _synthetic_sample("img_2")], tmp_path / "figs"))


def test_xai_grid_empty_samples_writes_nothing(tmp_path):
    assert plot_xai_grid([], tmp_path / "figs") == []
    assert not (tmp_path / "figs").exists()


# --- Orchestrator --------------------------------------------------------


def test_build_all_figures_skips_missing_inputs(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    report = build_all_figures([run_dir], tmp_path / "figs")
    assert all(entry["status"] == "skipped" for entry in report.values())
    assert set(report) == {"training_curves", "confusion_matrix", "roc_pr_curves",
                           "per_class_metrics", "iou_comparison", "profiling", "xai_overlay_grid"}
    assert "history.csv" in report["training_curves"]["reason"]
    assert not list((tmp_path / "figs").glob("*.png"))


def test_build_all_figures_full_synthetic_run(tmp_path):
    run_dir = tmp_path / "runs" / "E03-hybrid-seed42"
    _write_history(run_dir)
    _write_test_metrics(run_dir)
    _write_test_predictions(run_dir)
    explain_dir = tmp_path / "explain" / "E03-hybrid-seed42"
    _write_explain(explain_dir, {"gradcam": 0.5, "gradcam_plus": 0.45, "eigencam": 0.4})
    profile_dir = tmp_path / "profile"
    _write_profiles(profile_dir)
    report = build_all_figures([run_dir], tmp_path / "figs",
                               explain_dirs=[explain_dir], profile_dir=profile_dir)
    for name in ("training_curves", "confusion_matrix", "roc_pr_curves",
                 "per_class_metrics", "iou_comparison", "profiling"):
        assert report[name]["status"] == "made", f"{name} was skipped: {report[name]}"
        _check_png_and_pdf(report[name]["paths"])
    # No per_image_iou.csv (and no manifest) in the fixture, so the grid is
    # skipped with a reason. The CSV check fires before the manifest check.
    assert report["xai_overlay_grid"]["status"] == "skipped"
    assert "per_image_iou.csv" in report["xai_overlay_grid"]["reason"]


def test_build_all_figures_demo(tmp_path):
    demo_dir = tmp_path / "demo_m3"
    demo_dir.mkdir()
    rng = np.random.default_rng(7)
    original = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    Image.fromarray(original).save(demo_dir / "demo_image.png")
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[80:150, 80:150] = 255
    Image.fromarray(mask).save(demo_dir / "demo_mask.png")
    heat = np.clip(rng.random((224, 224)), 0, 1)
    np.save(demo_dir / "heatmap_efficientnet_b0.npy", heat)
    np.save(demo_dir / "heatmap_hybrid.npy", heat)
    summary = {
        "demo": "Milestone 3 teacher demo",
        "synthetic": True,
        "results": {
            "efficientnet_b0": {"model": "EfficientNet-B0", "status": "ran", "iou_0.5": 0.42},
            "hybrid": {"model": "Hybrid EfficientNet-ViT", "status": "ran", "iou_0.5": 0.38},
        },
    }
    (demo_dir / "demo_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    report = build_all_figures([demo_dir], tmp_path / "figs", demo=True)
    assert report["iou_comparison"]["status"] == "made"
    assert report["xai_overlay_grid"]["status"] == "made"
    for name in ("training_curves", "confusion_matrix", "roc_pr_curves", "per_class_metrics", "profiling"):
        assert report["xai_overlay_grid"]["status"] == "made"
        assert report[name]["status"] == "skipped"
    made_files = sorted(p.name for p in (tmp_path / "figs").glob("*"))
    assert all(name.startswith("demo_") for name in made_files if name.endswith((".png", ".pdf")))
    assert (tmp_path / "figs" / "README.md").exists()
    assert "synthetic" in (tmp_path / "figs" / "README.md").read_text(encoding="utf-8")


# --- CLI ---------------------------------------------------------------


def test_cli_figures_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["figures", "--help"])
    assert exc.value.code == 0


def test_cli_figures_on_synthetic_run(tmp_path):
    run_dir = tmp_path / "runs" / "E03-hybrid-seed42"
    _write_history(run_dir)
    _write_test_metrics(run_dir)
    _write_test_predictions(run_dir)
    explain_dir = tmp_path / "explain" / "E03-hybrid-seed42"
    _write_explain(explain_dir, {"gradcam": 0.5, "gradcam_plus": 0.45, "eigencam": 0.4})
    out = tmp_path / "figs"
    assert main(["figures", "--run", str(run_dir), "--explain", str(explain_dir), "--out", str(out)]) == 0
    assert (out / "training_curves.png").exists()
    assert (out / "confusion_matrix.pdf").exists()
    assert (out / "iou_comparison.png").exists()


def test_cli_figures_missing_run_returns_one(tmp_path):
    assert main(["figures", "--run", str(tmp_path / "nope"), "--out", str(tmp_path / "figs")]) == 1
