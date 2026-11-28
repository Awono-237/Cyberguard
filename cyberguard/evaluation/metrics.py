"""Métriques d'évaluation, comparaison CNN-LSTM / Règles / Hybride et décomposition du FAR."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from cyberguard.rules.fusion import AdaptiveFusion


def compute_far_fnr(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    benign_idx: int,
) -> tuple[float, float, dict[str, int]]:
    """Calcule le taux de fausses alertes (FAR %) et de faux négatifs (FNR %)."""
    t_att = y_true != benign_idx
    p_att = y_pred != benign_idx
    vp = int((t_att & p_att).sum())
    vn = int((~t_att & ~p_att).sum())
    fp = int((~t_att & p_att).sum())
    fn = int((t_att & ~p_att).sum())
    far = 100.0 * fp / max(fp + vn, 1)
    fnr = 100.0 * fn / max(fn + vp, 1)
    return far, fnr, {"VP": vp, "VN": vn, "FP": fp, "FN": fn}


def compute_global_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    benign_idx: int,
) -> dict[str, float]:
    """Calcule Accuracy, Precision, Recall, F1 (pondérés), FAR et FNR en pourcentage."""
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    far, fnr, counts = compute_far_fnr(y_true, y_pred, benign_idx)
    return {
        "Accuracy": 100.0 * float(acc),
        "Precision": 100.0 * float(prec),
        "Recall": 100.0 * float(rec),
        "F1": 100.0 * float(f1),
        "FAR": float(far),
        "FNR": float(fnr),
        **counts,
    }


def compute_per_class_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    """Retourne un DataFrame des performances par classe."""
    n_classes = len(class_names)
    rep = classification_report(
        y_true,
        y_pred,
        labels=np.arange(n_classes),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    rows = {
        name: {
            "Support": int(rep[name]["support"]),
            "Precision (%)": 100.0 * float(rep[name]["precision"]),
            "Rappel (%)": 100.0 * float(rep[name]["recall"]),
            "F1 (%)": 100.0 * float(rep[name]["f1-score"]),
        }
        for name in class_names
        if name in rep
    }
    return pd.DataFrame(rows).T


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Calcule la matrice de confusion brute sur [0..n_classes-1]."""
    return confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))


def compute_roc_macro(
    y_true: np.ndarray,
    P: np.ndarray,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calcule la courbe ROC moyenne macro et son AUC."""
    Y = label_binarize(y_true, classes=np.arange(n_classes))
    if n_classes == 2 and Y.shape[1] == 1:
        Y = np.hstack([1 - Y, Y])
    present = [c for c in range(n_classes) if Y[:, c].sum() > 0 and (len(Y) - Y[:, c].sum()) > 0]
    grid = np.linspace(0.0, 1.0, 400)
    if not present:
        return grid, grid, 0.5
    tprs = []
    for c in present:
        fpr, tpr, _ = roc_curve(Y[:, c], P[:, c])
        tprs.append(np.interp(grid, fpr, tpr))
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0] = 0.0
    return grid, mean_tpr, float(auc(grid, mean_tpr))


def compare_approaches(
    y_true: np.ndarray,
    P_dl: np.ndarray,
    P_rules: np.ndarray,
    cov: np.ndarray,
    w_rules: np.ndarray,
    fusion: AdaptiveFusion,
    benign_idx: int,
    virt: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compare CNN-LSTM seul, Règles expertes seules, Fusion fixe et Hybride adaptatif."""
    pred_dl = P_dl.argmax(axis=1)
    pred_rules = np.where(cov == 1, P_rules.argmax(axis=1), benign_idx)
    if virt is not None:
        # Pour R3 virtuelle, une couverture positive indique un flux suspect (non bénin)
        pred_rules = np.where((cov == 1) & virt, (benign_idx + 1) % P_rules.shape[1], pred_rules)

    pred_fixed, _, _, _ = fusion.decide(
        P_dl, P_rules, cov, w_rules,
        alpha=0.5, use_rules_priority=False, use_suppression=False, virt=virt,
    )
    pred_hybrid, S_hyb, _, _ = fusion.decide(
        P_dl, P_rules, cov, w_rules,
        use_rules_priority=True, use_suppression=True, virt=virt,
    )

    approaches: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "CNN-LSTM seul": (pred_dl, P_dl),
        "Règles expertes seules": (pred_rules, P_rules),
        "Fusion fixe (alpha=0.5)": (pred_fixed, 0.5 * P_dl + 0.5 * P_rules),
        "Hybride (CNN-LSTM + Règles)": (pred_hybrid, S_hyb),
    }

    rows: dict[str, dict[str, Any]] = {}
    n_classes = P_dl.shape[1]
    for name, (yp, probs) in approaches.items():
        m = compute_global_metrics(y_true, yp, benign_idx)
        _, _, macro_auc = compute_roc_macro(y_true, probs, n_classes)
        m["AUC_macro"] = macro_auc
        rows[name] = m
    return pd.DataFrame(rows).T


def decompose_far_reduction(
    y_true: np.ndarray,
    P_dl: np.ndarray,
    P_rules: np.ndarray,
    cov: np.ndarray,
    w_rules: np.ndarray,
    rid: np.ndarray,
    fusion: AdaptiveFusion,
    benign_idx: int,
    virt: np.ndarray | None = None,
) -> dict[str, float]:
    """Décompose la réduction du FAR sans double comptage entre R0, suppression et alpha."""
    far_base = compute_far_fnr(y_true, P_dl.argmax(axis=1), benign_idx)[0]
    pred_hyb = fusion.decide(P_dl, P_rules, cov, w_rules, virt=virt)[0]
    far_hyb = compute_far_fnr(y_true, pred_hyb, benign_idx)[0]
    red_tot = far_base - far_hyb

    if red_tot <= 1e-9:
        return {
            "R0 (appui symbolique)": 0.0,
            "Suppression (seuil 0.60)": 0.0,
            "Alpha adaptatif (+ priorité)": 0.0,
        }

    # 1) Effet isolé de la suppression : Hybride complet vs Hybride sans suppression
    pred_ns = fusion.decide(P_dl, P_rules, cov, w_rules, use_suppression=False, virt=virt)[0]
    far_ns = compute_far_fnr(y_true, pred_ns, benign_idx)[0]
    part_supp = float(np.clip(100.0 * (far_ns - far_hyb) / red_tot, 0.0, 100.0))

    # 2) Effet isolé de R0 : comparaison à use_suppression=False identique (évite le double comptage)
    Pr_nor0 = P_rules.copy()
    cov_nor0 = cov.copy()
    m0 = rid == "R0"
    Pr_nor0[m0] = 1.0 / P_rules.shape[1]
    cov_nor0[m0] = 0.0
    pred_nor0 = fusion.decide(P_dl, Pr_nor0, cov_nor0, w_rules, use_suppression=False, virt=virt)[0]
    far_nor0 = compute_far_fnr(y_true, pred_nor0, benign_idx)[0]
    part_r0 = float(np.clip(100.0 * (far_nor0 - far_ns) / red_tot, 0.0, 100.0))

    part_alpha = max(0.0, 100.0 - part_supp - part_r0)
    return {
        "R0 (appui symbolique)": round(part_r0, 1),
        "Suppression (seuil 0.60)": round(part_supp, 1),
        "Alpha adaptatif (+ priorité)": round(part_alpha, 1),
    }
