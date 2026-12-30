"""Générateur de graphiques Matplotlib pour les tableaux de bord CyberGuard."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)


def plot_severity_bar(by_sev: dict[str, int]) -> plt.Figure:
    sev_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
    colors_map = {
        "CRITICAL": "#DC2626",
        "HIGH": "#EA580C",
        "MEDIUM": "#D97706",
        "LOW": "#2563EB",
        "INFO": "#64748B",
    }
    labels = [s for s in sev_order if s in by_sev]
    values = [int(by_sev[s]) for s in labels]
    colors = [colors_map.get(s, "#475569") for s in labels]

    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=120)
    bars = ax.bar(labels, values, color=colors, width=0.58)
    _style_axis(ax)
    ax.set_ylabel("Nombre d'alertes")
    ax.set_title("Alertes par niveau de gravité", fontsize=11, fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


def plot_origin_bar(by_orig: dict[str, int]) -> plt.Figure:
    labels = list(by_orig.keys())
    values = [int(v) for v in by_orig.values()]

    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=120)
    bars = ax.bar(labels, values, color="#1D4ED8", width=0.55)
    _style_axis(ax)
    ax.set_ylabel("Nombre de détections")
    ax.set_title("Répartition des détections par origine", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


def plot_attack_categories_barh(by_type: dict[str, int]) -> plt.Figure:
    items = sorted(by_type.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    values = [int(v) for _, v in items]

    fig, ax = plt.subplots(figsize=(6.2, max(3.6, 0.35 * len(labels) + 1.2)), dpi=120)
    bars = ax.barh(labels, values, color="#0F766E", height=0.62)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.set_xlabel("Nombre d'alertes")
    ax.set_title("Statistiques par catégorie d'attaque", fontsize=11, fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(val, bar.get_y() + bar.get_height() / 2, f" {val}", va="center", ha="left", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_incidents_timeline(ts_series: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=120)
    ax.plot(ts_series.index, ts_series.values, marker="o", markersize=4, linewidth=1.8, color="#2563EB")
    ax.fill_between(ts_series.index, ts_series.values, alpha=0.14, color="#2563EB")
    _style_axis(ax)
    ax.set_ylabel("Occurrences")
    ax.set_title("Évolution temporelle des incidents", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def plot_mitre_techniques_barh(alerts: list[dict[str, Any]], top_n: int = 8) -> plt.Figure | None:
    """Graphique des techniques MITRE ATT&CK les plus détectées (données live Supabase)."""
    counts: dict[str, int] = {}
    for a in alerts:
        tid = str(a.get("mitre_technique_id") or "").strip()
        if not tid:
            continue
        tname = str(a.get("mitre_technique_name") or "").strip()
        lbl = f"{tid} — {tname[:26]}" if tname else tid
        counts[lbl] = counts.get(lbl, 0) + max(int(a.get("occurrence_count") or 1), 1)
    if not counts:
        return None
    items = sorted(counts.items(), key=lambda kv: kv[1])[-top_n:]
    labels = [k for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(6.2, max(3.6, 0.42 * len(labels) + 1.2)), dpi=120)
    bars = ax.barh(labels, values, color="#7C3AED", height=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.set_xlabel("Occurrences détectées")
    ax.set_title("Techniques MITRE ATT&CK détectées (Supabase)", fontsize=11, fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(val, bar.get_y() + bar.get_height() / 2, f" {val}", va="center", ha="left", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_top_sources_barh(alerts: list[dict[str, Any]], top_n: int = 8) -> plt.Figure | None:
    """Graphique des adresses IP / sources les plus actives dans les alertes (données live Supabase)."""
    counts: dict[str, int] = {}
    for a in alerts:
        src = str(a.get("src_ip") or a.get("endpoint") or "").strip()
        if not src:
            continue
        counts[src] = counts.get(src, 0) + max(int(a.get("occurrence_count") or 1), 1)
    if not counts:
        return None
    items = sorted(counts.items(), key=lambda kv: kv[1])[-top_n:]
    labels = [k for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(6.2, max(3.6, 0.42 * len(labels) + 1.2)), dpi=120)
    bars = ax.barh(labels, values, color="#BE185D", height=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.set_xlabel("Occurrences")
    ax.set_title("Top sources / IP attaquantes (Supabase)", fontsize=11, fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(val, bar.get_y() + bar.get_height() / 2, f" {val}", va="center", ha="left", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_confidence_distribution(alerts: list[dict[str, Any]]) -> plt.Figure | None:
    """Histogramme des scores de confiance des détections actives (données live Supabase)."""
    confs: list[float] = []
    for a in alerts:
        try:
            c = float(a.get("confidence", 0.0))
            if 0.0 <= c <= 1.0:
                confs.append(c * 100.0)
        except Exception:
            continue
    if not confs:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=120)
    bins = np.linspace(50, 100, 11)
    ax.hist(confs, bins=bins, color="#0284C7", edgecolor="white", alpha=0.88)
    _style_axis(ax)
    ax.set_xlabel("Score de confiance (%)")
    ax.set_ylabel("Nombre d'alertes")
    ax.set_title(f"Distribution de la confiance (moy. {np.mean(confs):.1f} %)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_runs_activity(runs: list[dict[str, Any]], max_runs: int = 10) -> plt.Figure | None:
    """Graphique des détections par session d'analyse enregistrée (données live Supabase)."""
    if not runs:
        return None
    recent = list(reversed(runs[:max_runs]))
    labels = [f"#{r.get('id', i+1)} {str(r.get('source_name', ''))[:14]}" for i, r in enumerate(recent)]
    dets = [int(r.get("detections_count") or 0) for r in recent]
    evts = [int(r.get("events_count") or 0) for r in recent]

    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=120)
    x = np.arange(len(labels))
    bars = ax.bar(x, dets, color="#059669", width=0.58, label="Détections")
    _style_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Nombre de détections")
    ax.set_title("Détections par session d'analyse (Supabase)", fontsize=11, fontweight="bold")
    for bar, val, ev in zip(bars, dets, evts):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val}\n({ev})", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    return fig


def plot_class_distribution_log(
    counts: dict[str, int],
    title: str,
    benign_names: tuple[str, ...] = ("BENIGN", "Normal"),
) -> plt.Figure:
    """Figure 3.2 - Distribution des classes à l'échelle logarithmique avant rééquilibrage."""
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    labels = [k for k, _ in items]
    values = [max(int(v), 1) for _, v in items]
    colors = ["#4A5568" if lbl in benign_names else "#4A7BA7" for lbl in labels]

    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=120)
    bars = ax.bar(labels, values, color=colors, width=0.65)
    ax.set_yscale("log")
    _style_axis(ax)
    ax.set_ylabel("Nombre de flux (échelle log)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
        lbl.set_fontsize(8.5)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.12,
            f"{val:,}".replace(",", " "),
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=20,
        )
    ax.set_ylim(top=max(values) * 3.5)
    fig.tight_layout()
    return fig


def plot_rebalancing_before_after(
    rebalance_stats: dict[str, dict[str, int]],
    class_names: list[str],
) -> plt.Figure:
    """Comparaison Train avant et après rééquilibrage (sous-échantillonnage + SMOTE)."""
    avant = rebalance_stats.get("avant", {})
    apres = rebalance_stats.get("apres", {})
    v_before = [int(avant.get(str(i), avant.get(i, 0))) for i in range(len(class_names))]
    v_after = [int(apres.get(str(i), apres.get(i, 0))) for i in range(len(class_names))]

    x = np.arange(len(class_names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=120)
    ax.bar(x - w / 2, [max(v, 1) for v in v_before], width=w, label="Avant rééquilibrage (Train)", color="#64748B")
    ax.bar(x + w / 2, [max(v, 1) for v in v_after], width=w, label="Après SMOTE / Cap (Train)", color="#1D4ED8")
    ax.set_yscale("log")
    _style_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Fenêtres (échelle log)")
    ax.set_title("Effet du rééquilibrage sur l'ensemble d'entraînement uniquement", fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_training_curves(history: dict[str, list[float]], dataset_label: str) -> plt.Figure:
    """Figure 3.3 - Courbes d'apprentissage CNN-LSTM (exactitude et perte)."""
    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    epochs = np.arange(1, max(len(acc), len(loss)) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=120)
    if acc:
        ax1.plot(epochs[: len(acc)], acc, marker="o", markersize=3.5, label="Entraînement", color="#1E3A5F")
    if val_acc:
        ax1.plot(epochs[: len(val_acc)], val_acc, marker="o", markersize=3.5, label="Validation", color="#8B7E66")
    _style_axis(ax1)
    ax1.set_title(f"Évolution de l'exactitude - {dataset_label}", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Exactitude (accuracy)")
    ax1.legend(frameon=False)

    if loss:
        ax2.plot(epochs[: len(loss)], loss, marker="o", markersize=3.5, label="Entraînement", color="#1E3A5F")
    if val_loss:
        ax2.plot(epochs[: len(val_loss)], val_loss, marker="o", markersize=3.5, label="Validation", color="#8B7E66")
    _style_axis(ax2)
    ax2.set_title(f"Évolution de la perte - {dataset_label}", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Perte (entropie croisée)")
    ax2.legend(frameon=False)

    fig.tight_layout()
    return fig


def plot_confusion_matrix_normalized(cm_df: pd.DataFrame, title: str) -> plt.Figure:
    """Figure 3.4 - Matrice de confusion normalisée par ligne (%) du modèle hybride."""
    mat = cm_df.to_numpy(dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm_pct = np.where(row_sums > 0, 100.0 * mat / np.maximum(row_sums, 1.0), 0.0)
    labels = [str(c) for c in cm_df.index]
    n = len(labels)

    fig, ax = plt.subplots(figsize=(max(6.2, 0.72 * n + 1.8), max(5.2, 0.62 * n + 1.5)), dpi=120)
    im = ax.imshow(norm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("% (ligne normalisée)")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(n):
        for j in range(n):
            val = norm_pct[i, j]
            if val >= 0.05 or i == j:
                txt_color = "white" if val > 52.0 else "#0F172A"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=7.5)

    fig.tight_layout()
    return fig


def plot_roc_curves(roc_dict: dict[str, dict[str, Any]], title: str) -> plt.Figure:
    """Figure 3.5 - Courbes ROC moyennées macro et AUC."""
    palette = {
        "Hybride (CNN-LSTM + Règles)": ("#0F3D5E", 2.4, "-"),
        "CNN-LSTM seul": ("#3B7197", 1.9, "-"),
        "Fusion fixe (alpha=0.5)": ("#6B8E9B", 1.7, "--"),
        "Random Forest": ("#7A7463", 1.7, "-"),
        "Règles expertes seules": ("#475569", 1.5, "-."),
    }
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=120)
    for name, curve in roc_dict.items():
        fpr = curve.get("fpr", [0.0, 1.0])
        tpr = curve.get("tpr", [0.0, 1.0])
        auc_v = float(curve.get("auc", 0.5))
        color, lw, ls = palette.get(name, ("#334155", 1.5, "-"))
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_v:.3f})", color=color, linewidth=lw, linestyle=ls)

    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=1.1, color="#94A3B8", label="Aléatoire (AUC = 0.500)")
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_accuracy_f1_comparison(
    cmp_df: pd.DataFrame,
    title: str,
    rf_baseline: dict[str, Any] | None = None,
) -> plt.Figure:
    """Figure 3.6 - Exactitude et F1-score par modèle."""
    names = list(cmp_df.index)
    accs = [float(cmp_df.loc[n, "Accuracy"]) for n in names]
    f1s = [float(cmp_df.loc[n, "F1"]) for n in names]
    if rf_baseline:
        names = ["Random Forest"] + names
        accs = [float(rf_baseline.get("Accuracy", 0.0))] + accs
        f1s = [float(rf_baseline.get("F1", 0.0))] + f1s

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=120)
    b1 = ax.bar(x - w / 2, accs, width=w, label="Exactitude (Accuracy %)", color="#1E3F66")
    b2 = ax.bar(x + w / 2, f1s, width=w, label="F1-score (%)", color="#6A8EAE")
    _style_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(max(0.0, min(accs + f1s) - 8.0), 104.0)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    return fig


def plot_far_reduction(cmp_df: pd.DataFrame, far_decomp: dict[str, float] | None, title: str) -> plt.Figure:
    """Graphique de réduction et décomposition du taux de faux positifs (FAR %)."""
    names = list(cmp_df.index)
    fars = [float(cmp_df.loc[n, "FAR"]) for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=120)
    bars1 = ax1.bar(names, fars, color=["#2563EB", "#94A3B8", "#0284C7", "#0F766E"][: len(names)], width=0.55)
    _style_axis(ax1)
    ax1.set_ylabel("FAR (%)")
    ax1.set_title(f"Taux de fausses alertes (FAR) - {title}", fontsize=10.5, fontweight="bold")
    ax1.tick_params(axis="x", rotation=18)
    for lbl in ax1.get_xticklabels():
        lbl.set_ha("right")
        lbl.set_fontsize(8)
    for bar, val in zip(bars1, fars):
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}%", ha="center", va="bottom", fontsize=8)

    if far_decomp:
        d_labels = list(far_decomp.keys())
        d_vals = [float(v) for v in far_decomp.values()]
        bars2 = ax2.barh(d_labels, d_vals, color="#0F766E", height=0.52)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
        ax2.set_axisbelow(True)
        ax2.set_xlabel("Part de réduction (%)")
        ax2.set_xlim(0, 108)
        ax2.set_title("Contribution des mécanismes anti-FAR", fontsize=10.5, fontweight="bold")
        for bar, val in zip(bars2, d_vals):
            ax2.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "Aucune réduction additionnelle requise\n(FAR déjà nul ou minimal)", ha="center", va="center")

    fig.tight_layout()
    return fig


def plot_per_class_f1(pc_df: pd.DataFrame, title: str) -> plt.Figure:
    """F1-score (%) détaillé par classe d'attaque."""
    df_s = pc_df.sort_values("F1 (%)", ascending=True)
    labels = [str(idx) for idx in df_s.index]
    vals = [float(v) for v in df_s["F1 (%)"]]
    colors = ["#DC2626" if v < 70 else ("#D97706" if v < 90 else "#1D4ED8") for v in vals]

    fig, ax = plt.subplots(figsize=(7.0, max(3.6, 0.36 * len(labels) + 1.2)), dpi=120)
    bars = ax.barh(labels, vals, color=colors, height=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.set_xlim(0, 108)
    ax.set_xlabel("F1-score (%)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    for bar, val in zip(bars, vals):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def plot_per_class_prf1(pc_df: pd.DataFrame, title: str) -> plt.Figure:
    """Precision, Rappel et F1 (%) par classe pour l'analyse de triage S.O.C."""
    df_s = pc_df.sort_values("F1 (%)", ascending=True)
    labels = [str(idx) for idx in df_s.index]
    y = np.arange(len(labels))
    h = 0.26

    fig, ax = plt.subplots(figsize=(8.0, max(4.2, 0.52 * len(labels) + 1.3)), dpi=120)
    ax.barh(y + h, df_s["Precision (%)"].astype(float), height=h, label="Precision (%)", color="#1D4ED8")
    ax.barh(y, df_s["Rappel (%)"].astype(float), height=h, label="Rappel (%)", color="#0F766E")
    ax.barh(y - h, df_s["F1 (%)"].astype(float), height=h, label="F1-score (%)", color="#D97706")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Score (%)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    return fig


def plot_top_features_importance(fs_df: pd.DataFrame, title: str, top_n: int = 15) -> plt.Figure:
    """Top variables réseau sélectionnées par consensus (IM normalisée et Random Forest)."""
    sub = fs_df.head(top_n).iloc[::-1]
    labels = [str(f) for f in sub["feature"]]
    mi = sub["MI_norm"].fillna(0.0).astype(float).to_numpy()
    rf = sub["RF_imp"].fillna(0.0).astype(float).to_numpy()
    rf_norm = rf / max(float(rf.max()), 1e-9)
    votes = sub["votes"].fillna(0).astype(int).to_numpy()

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.2, max(4.5, 0.38 * len(labels) + 1.2)), dpi=120)
    ax.barh(y + h / 2, mi, height=h, label="Information Mutuelle (norm.)", color="#1E3F66")
    ax.barh(y - h / 2, rf_norm, height=h, label="Importance Random Forest (norm.)", color="#6A8EAE")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lbl} ({v}/3)" for lbl, v in zip(labels, votes)], fontsize=8.5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Score d'importance normalisé [0, 1]")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    return fig


def plot_live_hybrid_explainability(preds_df: pd.DataFrame, title: str) -> plt.Figure:
    """Explicabilité S.O.C d'une analyse réseau : distribution de alpha et règles déclenchées."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=120)
    alphas = preds_df["alpha"].astype(float).to_numpy()
    ax1.hist(alphas, bins=15, range=(0.0, 1.0), color="#1D4ED8", edgecolor="white", alpha=0.88)
    _style_axis(ax1)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_xlabel("Poids adaptatif α (0 = Règles, 1 = CNN-LSTM)")
    ax1.set_ylabel("Nombre de fenêtres")
    ax1.set_title(f"Arbitrage α - {title}", fontsize=10.5, fontweight="bold")

    rule_counts = (
        preds_df["regle_declenchee"]
        .fillna("Aucune")
        .replace("", "Aucune")
        .astype(str)
        .value_counts()
        .head(8)
        .iloc[::-1]
    )
    ax2.barh(rule_counts.index.tolist(), rule_counts.values.tolist(), color="#0F766E", height=0.58)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Fenêtres déclenchées")
    ax2.set_title("Règles expertes sollicitées", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    return fig

