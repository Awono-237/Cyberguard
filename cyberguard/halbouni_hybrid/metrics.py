"""Métriques d'évaluation conformes aux équations (5)-(8) de Halbouni et al. (2022) :
Accuracy (ACC), Detection Rate (DR), False Alarm Rate (FAR), Precision (Pr), F1-score,
et métriques par classe (DR_c, FAR_c) pour les figures K-Fold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Calcule ACC, Pr, DR, F1, FAR (%) en classification binaire (0=Normal, 1=Attack).

    Eq. (5): ACC = (TP + TN) / (TP + TN + FP + FN)
    Eq. (6): DR  = TP / (TP + FN)
    Eq. (7): FAR = FP / (FP + TN)
    Eq. (8): Pr  = TP / (TP + FP)
    F1 = 2 * Pr * DR / (Pr + DR)
    """
    yt = (np.asarray(y_true) != 0).astype(int)
    yp = (np.asarray(y_pred) != 0).astype(int)
    tp = int(((yt == 1) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())

    acc = 100.0 * (tp + tn) / max(tp + tn + fp + fn, 1)
    dr = 100.0 * tp / max(tp + fn, 1)
    far = 100.0 * fp / max(fp + tn, 1)
    pr = 100.0 * tp / max(tp + fp, 1)
    f1 = (2.0 * pr * dr / (pr + dr)) if (pr + dr) > 0 else 0.0

    return {
        "ACC": round(acc, 2),
        "PR": round(pr, 2),
        "DR": round(dr, 2),
        "F1": round(f1, 2),
        "FAR": round(far, 2),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    normal_idx: int = 0,
) -> dict[str, Any]:
    """Calcule ACC, Pr, DR, F1 (pondérés), FAR global (%) et Macro-DR/Macro-F1 en multiclasse."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    acc = 100.0 * float(accuracy_score(yt, yp))
    pr_w, dr_w, f1_w, _ = precision_recall_fscore_support(
        yt, yp, average="weighted", zero_division=0
    )
    pr_m, dr_m, f1_m, _ = precision_recall_fscore_support(
        yt, yp, average="macro", zero_division=0
    )

    # FAR global sur le trafic normal (Normal prédit comme une attaque)
    is_norm = yt == normal_idx
    fp_norm = int((is_norm & (yp != normal_idx)).sum())
    tn_norm = int((is_norm & (yp == normal_idx)).sum())
    far_global = 100.0 * fp_norm / max(fp_norm + tn_norm, 1)

    # FAR moyen par classe (One-vs-Rest) utilisé dans les figures Halbouni
    cm = confusion_matrix(yt, yp, labels=np.arange(n_classes))
    total = int(cm.sum())
    fars_ovr = []
    for c in range(n_classes):
        tp_c = cm[c, c]
        fn_c = cm[c, :].sum() - tp_c
        fp_c = cm[:, c].sum() - tp_c
        tn_c = total - tp_c - fn_c - fp_c
        fars_ovr.append(100.0 * fp_c / max(fp_c + tn_c, 1))

    return {
        "ACC": round(acc, 2),
        "PR": round(100.0 * float(pr_w), 2),
        "DR": round(100.0 * float(dr_w), 2),
        "F1": round(100.0 * float(f1_w), 2),
        "FAR": round(float(np.mean(fars_ovr)), 2),
        "FAR_normal": round(far_global, 2),
        "Macro_DR": round(100.0 * float(dr_m), 2),
        "Macro_F1": round(100.0 * float(f1_m), 2),
    }


def compute_per_class_dr_far(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, dict[str, float]]:
    """Calcule DR (%) et FAR (%) One-vs-Rest pour chaque classe (Halbouni Figs. 5-10)."""
    n_classes = len(class_names)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    total = int(cm.sum())
    out: dict[str, dict[str, float]] = {}
    for c, name in enumerate(class_names):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = int(total - tp - fn - fp)
        dr = 100.0 * tp / max(tp + fn, 1)
        far = 100.0 * fp / max(fp + tn, 1)
        pr = 100.0 * tp / max(tp + fp, 1)
        f1 = (2.0 * pr * dr / (pr + dr)) if (pr + dr) > 0 else 0.0
        out[name] = {
            "DR": round(dr, 2),
            "FAR": round(far, 2),
            "PR": round(pr, 2),
            "F1": round(f1, 2),
            "Support": int(tp + fn),
        }
    return out
