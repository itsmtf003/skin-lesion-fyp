"""Evaluation metrics and computational profiling."""
from .metrics import (
    accuracy_score,
    classification_report_dict,
    confusion_matrix_list,
    macro_f1_score,
    mean_std_across_seeds,
    per_class_scores,
    roc_auc_ovr,
)
from .profile import (
    benchmark_latency,
    count_gflops,
    count_parameters,
    device_name,
    profile_model,
    profile_model_by_name,
    write_profile_report,
)

__all__ = [
    "accuracy_score",
    "benchmark_latency",
    "classification_report_dict",
    "confusion_matrix_list",
    "count_gflops",
    "count_parameters",
    "device_name",
    "macro_f1_score",
    "mean_std_across_seeds",
    "per_class_scores",
    "profile_model",
    "profile_model_by_name",
    "roc_auc_ovr",
    "write_profile_report",
]
