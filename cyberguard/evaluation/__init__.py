"""Module d'évaluation et de comparaison des modèles CyberGuard."""

from .metrics import (
    compare_approaches,
    compute_confusion_matrix,
    compute_far_fnr,
    compute_global_metrics,
    compute_per_class_report,
    compute_roc_macro,
    decompose_far_reduction,
)

__all__ = [
    "compute_far_fnr",
    "compute_global_metrics",
    "compute_per_class_report",
    "compute_confusion_matrix",
    "compute_roc_macro",
    "compare_approaches",
    "decompose_far_reduction",
]
