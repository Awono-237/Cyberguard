"""Générateur de toutes les 19 figures scientifiques améliorées (300 DPI)
pour la méthode Halbouni et al. (2022) enrichie par Règles Expertes (CyberGuard Hybride).

Lit reports/halbouni_hybrid/results_all.json et exporte dans reports/halbouni_hybrid/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT_DIR / "reports" / "halbouni_hybrid" / "results_all.json"
FIG_DIR = ROOT_DIR / "reports" / "halbouni_hybrid" / "figures"

# Palette académique contrastée & accessible (daltonisme-friendly)
PALETTE = [
    "#1D4ED8",  # Bleu roi
    "#DC2626",  # Rouge carmin
    "#059669",  # Émeraude
    "#D97706",  # Ambre
    "#7C3AED",  # Violet
    "#0891B2",  # Cyan
    "#BE185D",  # Magenta
    "#4B5563",  # Ardoise
    "#65A30D",  # Olive
    "#EA580C",  # Orange brûlé
]

DS_COLORS = {
    "cicids2017": "#1D4ED8",
    "unsw_nb15": "#DC2626",
    "wsn_ds": "#059669",
}
DS_LABELS = {
    "cicids2017": "CIC-IDS2017",
    "unsw_nb15": "UNSW-NB15",
    "wsn_ds": "WSN-DS",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CBD5E1",
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
})


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, filename: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 1 : Organigramme méthodologique amélioré (Halbouni Fig. 1 + Innovation)
# ---------------------------------------------------------------------------
def make_fig01_methodology() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(
        7.0, 6.45,
        "Figure 1 — Méthodologie Hybride : CNN-LSTM Empilé (Halbouni et al.) + Innovation Règles Expertes Neuro-Symboliques",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A",
    )

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_c: str = "#0F172A") -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.1, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h / 2 - 0.18, body, ha="center", va="center", fontsize=8.0, color="#334155", linespacing=1.35)

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155", lw: float = 1.6) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.32", color=color, lw=lw),
        )

    # Bloc 1 : Datasets
    box(0.3, 3.6, 2.5, 2.2, "1. Préparation Datasets",
        "• CIC-IDS2017 (6 cl., 77 var.)\n• UNSW-NB15 (10 cl., 42 var.)\n• WSN-DS (5 cl., 18 var.)\n• Nettoyage NaN/Inf/Doublons",
        "#EFF6FF", "#2563EB", "#1E3A8A")

    # Bloc 2 : Prétraitement sans fuite
    box(3.3, 3.6, 2.8, 2.2, "2. Prétraitement Anti-Fuite",
        "• Encodage Ordinal (Train)\n• StandardScaler (Eq. 2)\n• SelectKBest (f_classif)\n• Split 80/20 + Stratified K-Fold",
        "#F0FDF4", "#16A34A", "#14532D")

    # Bloc 3A : Deep Learning CNN-LSTM
    box(6.7, 4.1, 3.2, 1.8, "3A. Modèle CNN-LSTM Empilé",
        "• 3× [Conv1D + MaxPool + BN\n      + LSTM + Dropout(0.2)]\n• Filtres (16, 32, 64) + Adam\n• FC Softmax → P_DL(x)",
        "#FEF3C7", "#D97706", "#78350F")

    # Bloc 3B : Innovation Règles Expertes
    box(6.7, 1.1, 3.3, 2.3, "3B. INNOVATION : Règles Expertes",
        "• Couche 1 : Protocole Métier\n  (LEACH WSN, TCP/TTL, Flags)\n• Couche 2 : Clauses SI...ALORS\n  calibrées sur Train (Pr ≥ 85%)\n• Sortie : P_Règles(x), cov(x)",
        "#FCE7F3", "#DB2777", "#831843")

    # Bloc 4 : Fusion Adaptative
    box(10.55, 2.4, 3.15, 2.6, "4. Fusion Neuro-Symbolique",
        "• α(x) = σ(βᵀ·g(x)) (L-BFGS-B/Val)\n• S(x) = α·P_DL + (1−α)·P_Règles\n• Arbitrage FAR & R0 bénin\n• Évaluation : ACC, DR, PR, F1,\n  FAR & Matrices de Confusion",
        "#EDE9FE", "#7C3AED", "#4C1D95")

    # Note K-Fold en bas à gauche
    box(0.3, 1.1, 5.95, 2.0, "Validation Scientifique & Anti-Surapprentissage",
        "• Stratified K-Fold (K ∈ {2, 4, 6, 8, 10}, optimal K = 8)\n"
        "• Ablations : CNN, LSTM, LSTM-CNN, CNN-LSTM,\n  Dropout (0.2 vs 0.5), Couches (1–4) & FC (1 vs 2)\n"
        "• Convergence 5–60 époques (ReduceLROnPlateau, BN)",
        "#F1F5F9", "#475569", "#0F172A")

    arrow(2.85, 4.7, 3.25, 4.7)
    arrow(6.15, 4.9, 6.65, 5.0)
    arrow(6.15, 4.2, 6.65, 2.5, color="#DB2777")
    arrow(9.95, 4.9, 10.45, 4.1, color="#D97706")
    arrow(9.95, 2.3, 10.45, 3.2, color="#DB2777")
    arrow(4.7, 3.05, 4.7, 3.55, color="#475569")

    _save(fig, "fig01_methodologie_hybride.png")


# ---------------------------------------------------------------------------
# FIG 2 : Architecture détaillée CNN-LSTM 3 blocs + Règles Expertes (Fig. 2)
# ---------------------------------------------------------------------------
def make_fig02_architecture() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 6.6), dpi=300)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        7.25, 6.85,
        "Figure 2 — Architecture Détaillée : CNN-LSTM Empilé à 3 Blocs (16 → 32 → 64) + Branche Règles Expertes & Fusion",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A",
    )

    def node(x: float, y: float, w: float, h: float, txt: str, fc: str, ec: str, fs: float = 8.4, bold: bool = False) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color="#0F172A", linespacing=1.25)

    def arr(x1: float, y1: float, x2: float, y2: float, c: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=c, lw=1.4))

    # Entrée
    node(0.25, 3.0, 1.55, 1.4, "Entrée\nFlux Réseau\nX ∈ ℝ^F\n(50 / 42 / 18)", "#E0F2FE", "#0284C7", 8.5, True)

    # 3 blocs CNN-LSTM (rangées y = 5.4, 4.1, 2.8)
    specs = [
        ("Bloc 1", "Conv1D\n16 × (k=3)\nReLU", "MaxPool(2)\n+\nBatchNorm", "LSTM (16)\nreturn_seq=T", "Dropout\n(0.2)", 5.35, "#DBEAFE", "#2563EB"),
        ("Bloc 2", "Conv1D\n32 × (k=3)\nReLU", "MaxPool(2)\n+\nBatchNorm", "LSTM (32)\nreturn_seq=T", "Dropout\n(0.2)", 4.05, "#E0E7FF", "#4F46E5"),
        ("Bloc 3", "Conv1D\n64 × (k=5)\nReLU", "MaxPool(2)\n+\nBatchNorm", "LSTM (64)\nreturn_seq=F", "Dropout\n(0.2)", 2.75, "#EDE9FE", "#7C3AED"),
    ]
    for label, c_txt, p_txt, l_txt, d_txt, y0, fc, ec in specs:
        ax.text(2.15, y0 + 0.92, label, fontsize=8.3, fontweight="bold", color=ec)
        node(2.15, y0, 1.55, 0.85, c_txt, fc, ec, 8.0)
        node(4.05, y0, 1.50, 0.85, p_txt, "#F0FDF4", "#16A34A", 8.0)
        node(5.90, y0, 1.55, 0.85, l_txt, "#FEF3C7", "#D97706", 8.0)
        node(7.80, y0, 1.25, 0.85, d_txt, "#FEE2E2", "#DC2626", 8.0)
        arr(3.72, y0 + 0.42, 4.02, y0 + 0.42)
        arr(5.57, y0 + 0.42, 5.87, y0 + 0.42)
        arr(7.47, y0 + 0.42, 7.77, y0 + 0.42)

    # Connexions séquentielles entre blocs 1 -> 2 -> 3
    arr(1.82, 3.9, 2.12, 5.75, "#2563EB")
    ax.plot([9.08, 9.25, 9.25, 1.98, 1.98, 2.12], [5.77, 5.77, 5.10, 5.10, 4.47, 4.47], color="#4F46E5", lw=1.3)
    ax.plot([9.08, 9.25, 9.25, 1.98, 1.98, 2.12], [4.47, 4.47, 3.80, 3.80, 3.17, 3.17], color="#7C3AED", lw=1.3)

    # Couche FC Softmax
    node(9.6, 3.3, 1.55, 1.45, "Couche FC\nDense(C)\nSoftmax\n→ P_DL(x)", "#FEF9C3", "#CA8A04", 8.5, True)
    arr(9.08, 3.17, 9.56, 3.9, "#7C3AED")

    # Branche inférieure : Moteur de Règles Expertes (Innovation)
    node(2.10, 0.55, 3.85, 1.60,
         "Couche 1 : Règles Protocole Métier\n• WSN-DS : LEACH (Is_CH, ADV_S, Data_BS)\n• CIC-IDS2017 : PortScan, DoS, Web, Patator\n• UNSW-NB15 : TTL, ct_state_ttl, rate, sbytes",
         "#FCE7F3", "#DB2777", 7.3)
    node(6.20, 0.55, 2.88, 1.60,
         "Couche 2 : Clauses Symboliques\nArbres bornés calibrés (Train)\nClauses SI...ET...ALORS\nPrécision ≥ 85% → P_Règles(x)",
         "#FDF2F8", "#BE185D", 7.6)
    arr(1.82, 3.25, 2.08, 1.35, "#DB2777")
    arr(5.97, 1.35, 6.17, 1.35, "#DB2777")

    # Fusion Adaptative & Décision Finale
    node(11.65, 1.75, 2.55, 2.9,
         "Fusion Adaptative\nNeuro-Symbolique\n\nα(x) = σ(βᵀ·g(x))\n\nS(x) = α·P_DL\n     + (1−α)·P_Règles\n\nPrédiction Optimale\n+ Justification Règle",
         "#F3E8FF", "#6D28D9", 8.5, True)
    arr(11.18, 4.02, 11.62, 3.6, "#CA8A04")
    arr(9.08, 1.37, 11.62, 2.4, "#BE185D")

    _save(fig, "fig02_architecture_cnn_lstm_regles.png")


# ---------------------------------------------------------------------------
# FIG 3 : Formules mathématiques Convolution, BatchNorm, LSTM & Fusion (Figs. 3 & 4)
# ---------------------------------------------------------------------------
def make_fig03_math_cnn_lstm() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)

    # Panel A : Convolution + BatchNorm + Dropout
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a) Extraction Spatiale : Convolution 1D, ReLU & Batch Normalization", fontsize=11, pad=8)

    # Matrice d'entrée illustrée (vecteur de caractéristiques -> noyau -> feature map)
    ax.text(0.4, 8.9, "Entrée normalisée X (SelectKBest)", fontsize=9, fontweight="bold", color="#1E3A8A")
    vals_in = [0.8, -0.4, 1.5, 2.1, -0.2, 0.9]
    for i, v in enumerate(vals_in):
        fc = "#BFDBFE" if 1 <= i <= 3 else "#EFF6FF"
        rect = mpatches.Rectangle((0.4 + i * 0.95, 7.6), 0.85, 0.85, facecolor=fc, edgecolor="#2563EB", lw=1.2)
        ax.add_patch(rect)
        ax.text(0.4 + i * 0.95 + 0.425, 8.02, f"{v:+.1f}", ha="center", va="center", fontsize=8.5)

    ax.text(6.6, 8.9, "Filtre w (k=3)", fontsize=9, fontweight="bold", color="#9A3412")
    ker = [1.0, 0.5, -0.5]
    for i, v in enumerate(ker):
        rect = mpatches.Rectangle((6.6 + i * 0.95, 7.6), 0.85, 0.85, facecolor="#FFEDD5", edgecolor="#EA580C", lw=1.2)
        ax.add_patch(rect)
        ax.text(6.6 + i * 0.95 + 0.425, 8.02, f"{v:+.1f}", ha="center", va="center", fontsize=8.5)

    eq_box = mpatches.FancyBboxPatch((0.35, 0.6), 9.3, 6.2, boxstyle="round,pad=0.15", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.3)
    ax.add_patch(eq_box)
    ax.text(
        0.65, 6.25,
        "1. Convolution + Activation ReLU (Éq. 1) :\n"
        r"   $Z_j = \mathrm{ReLU}\!\left(\sum_{i=1}^{k} w_i v_{j+i-1} + b\right) = \max(0,\, z_j)$"
        "\n\n2. Max-Pooling (taille 2) :\n"
        r"   $P_m = \max(Z_{2m-1},\, Z_{2m})$  (réduction dimensionnelle & robustesse)"
        "\n\n3. Batch Normalization (Éq. 2 et 3) :\n"
        r"   $\hat{X} = \frac{X - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad \hat{Y} = \gamma \hat{X} + \beta$"
        "\n\n4. Régularisation Anti-Surapprentissage :\n"
        r"   Dropout ($p = 0.2$) + ReduceLROnPlateau + Stratified K-Fold ($K=8$)",
        va="top", ha="left", fontsize=9.2, color="#0F172A", linespacing=1.45,
    )

    # Panel B : Cellule LSTM & Fusion Neuro-Symbolique
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(b) Extraction Temporelle (LSTM) & Fusion Neuro-Symbolique (Innovation)", fontsize=11, pad=8)

    # Schéma compact des 4 portes LSTM
    gates = [
        (0.6, 7.65, "Oubli\n$f_t = \\sigma$", "#DBEAFE", "#2563EB"),
        (2.8, 7.65, "Entrée\n$i_t = \\sigma$", "#DCFCE7", "#16A34A"),
        (5.0, 7.65, "Candidat\n$\\tilde{C}_t = \\tanh$", "#FEF3C7", "#D97706"),
        (7.2, 7.65, "Sortie\n$O_t = \\sigma$", "#FCE7F3", "#DB2777"),
    ]
    for gx, gy, gtxt, gfc, gec in gates:
        r = mpatches.FancyBboxPatch((gx, gy), 1.9, 1.35, boxstyle="round,pad=0.06", facecolor=gfc, edgecolor=gec, lw=1.4)
        ax2.add_patch(r)
        ax2.text(gx + 0.95, gy + 0.67, gtxt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    eq_box2 = mpatches.FancyBboxPatch((0.35, 0.6), 9.3, 6.2, boxstyle="round,pad=0.15", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.3)
    ax2.add_patch(eq_box2)
    ax2.text(
        0.65, 6.25,
        "5. Équations des Portes LSTM (Éq. 4 complétée) :\n"
        r"   $f_t = \sigma(U_f X_t + W_f h_{t-1} + b_f), \quad i_t = \sigma(U_i X_t + W_i h_{t-1} + b_i)$"
        "\n"
        r"   $C_t = f_t \odot C_{t-1} + i_t \odot \tanh(U_c X_t + W_c h_{t-1} + b_c)$"
        "\n"
        r"   $O_t = \sigma(b_o + U_o X_t + W_o h_{t-1}), \quad h_t = O_t \odot \tanh(C_t)$"
        "\n\n6. Innovation — Fusion Adaptative Neuro-Symbolique :\n"
        r"   $u(P) = 1 - \frac{H(P)}{\log C}, \qquad \alpha(x) = \sigma(\boldsymbol{\beta}^\top \mathbf{g}(x))$"
        "\n"
        r"   $S_{\mathrm{hybride}}(x) = \alpha(x)\, P_{\mathrm{CNN\text{-}LSTM}}(x) + (1 - \alpha(x))\, P_{\mathrm{R\grave{e}gles}}(x)$",
        va="top", ha="left", fontsize=9.1, color="#0F172A", linespacing=1.48,
    )

    fig.suptitle("Figure 3 — Formules Mathématiques : CNN-LSTM (Halbouni et al.) & Innovation Règles Expertes", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig03_convolution_et_lstm.png")


# ---------------------------------------------------------------------------
# FIG 4 : Nettoyage des 3 datasets & Impact SelectKBest
# ---------------------------------------------------------------------------
def make_fig04_cleaning_and_features(res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=300)
    ds_order = ["cicids2017", "unsw_nb15", "wsn_ds"]
    for ax, name in zip(axes, ds_order):
        rows = res["phase2"][name]["feature_selection"]
        ks = [r["No_of_features"] for r in rows]
        acc_dl = [r["ACC"] for r in rows]
        acc_hy = [r["ACC_Hybride"] for r in rows]
        far_dl = [r["FAR"] for r in rows]
        far_hy = [r["FAR_Hybride"] for r in rows]

        ax2 = ax.twinx()
        l1 = ax.plot(ks, acc_dl, "o--", color="#2563EB", lw=1.8, ms=6, label="ACC CNN-LSTM (%)")
        l2 = ax.plot(ks, acc_hy, "s-", color="#059669", lw=2.3, ms=6.5, label="ACC Hybride + Règles (%)")
        l3 = ax2.plot(ks, far_dl, "^--", color="#F59E0B", lw=1.6, ms=5.5, label="FAR CNN-LSTM (%)")
        l4 = ax2.plot(ks, far_hy, "d-", color="#DC2626", lw=2.0, ms=6, label="FAR Hybride + Règles (%)")

        _style_ax(ax)
        ax2.spines["top"].set_visible(False)
        ax.set_title(f"{DS_LABELS[name]} (SelectKBest)", fontsize=11)
        ax.set_xlabel("Nombre de caractéristiques (K)")
        ax.set_ylabel("Accuracy (%)", color="#1E3A8A")
        ax2.set_ylabel("False Alarm Rate — FAR (%)", color="#B91C1C")
        ax.set_xticks(ks)

        lines = l1 + l2 + l3 + l4
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="lower right", fontsize=7.8)

    fig.suptitle("Figure 4 — Effet de la Sélection de Caractéristiques (SelectKBest) : CNN-LSTM vs Hybride + Règles Expertes", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig04_nettoyage_et_selectkbest.png")


# ---------------------------------------------------------------------------
# FIGS 5-10 : K-Fold par classe (DR et FAR) pour CIC-IDS2017, UNSW-NB15, WSN-DS
# ---------------------------------------------------------------------------
def make_kfold_per_class_fig(
    res: dict[str, Any],
    dataset: str,
    metric: str,
    fig_num: int,
    filename: str,
) -> None:
    p4 = res["phase4"][dataset]
    ks = [2, 4, 6, 8, 10]
    classes = p4["confusion_k8"]["classes"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300, sharey=True)
    panels = [
        (axes[0], p4["per_class_dl"], f"(a) CNN-LSTM seul — {DS_LABELS[dataset]}"),
        (axes[1], p4["per_class_hybrid"], f"(b) Hybride CNN-LSTM + Règles Expertes — {DS_LABELS[dataset]}"),
    ]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

    handles_all, labels_all = [], []
    for idx_p, (ax, data_by_k, title) in enumerate(panels):
        for i, cls in enumerate(classes):
            ys = [data_by_k[str(k)][cls][metric] for k in ks]
            ln, = ax.plot(
                ks, ys,
                marker=markers[i % len(markers)],
                color=PALETTE[i % len(PALETTE)],
                linewidth=2.0, markersize=6, label=cls,
            )
            if idx_p == 0:
                handles_all.append(ln)
                labels_all.append(cls)
        _style_ax(ax)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Stratified K-Fold (K)")
        ax.set_xticks(ks)
        if metric == "DR":
            ax.set_ylim(-2, 104)

    ylabel = "Detection Rate — DR (%)" if metric == "DR" else "False Alarm Rate — FAR (%)"
    axes[0].set_ylabel(ylabel)
    metric_fr = "le taux de détection (DR)" if metric == "DR" else "le taux de fausses alertes (FAR)"
    fig.suptitle(
        f"Figure {fig_num} — Effet de la Validation Croisée Stratified K-Fold sur {metric_fr} par classe ({DS_LABELS[dataset]})",
        fontsize=12.2, fontweight="bold", y=0.99,
    )
    ncol_leg = min(len(classes), 5)
    fig.legend(
        handles_all, labels_all,
        loc="lower center", bbox_to_anchor=(0.5, -0.06),
        ncol=ncol_leg, fontsize=8.8, frameon=True,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    _save(fig, filename)


# ---------------------------------------------------------------------------
# FIGS 11-14 : Effet des Époques (5..60 à K=8) sur DR et FAR (Binaire & Multiclasse)
# ---------------------------------------------------------------------------
def make_epoch_fig(
    res: dict[str, Any],
    task: str,
    metric: str,
    fig_num: int,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=300)
    ds_order = ["cicids2017", "wsn_ds", "unsw_nb15"]

    for name in ds_order:
        miles = res["phase5"][name][task]["milestones"]
        eps = [m["epoch"] for m in miles]
        y_dl = [m["dl"][metric] for m in miles]
        y_hy = [m["hybrid"][metric] for m in miles]
        col = DS_COLORS[name]

        ax.plot(eps, y_dl, linestyle="--", marker="o", ms=5.5, lw=1.7, color=col, alpha=0.72,
                label=f"{DS_LABELS[name]} — CNN-LSTM seul")
        ax.plot(eps, y_hy, linestyle="-", marker="s", ms=6.5, lw=2.5, color=col,
                label=f"{DS_LABELS[name]} — Hybride + Règles")

        # Annoter le premier (5 ép.) et le dernier point (60 ép.) de l'Hybride
        ax.annotate(f"{y_hy[0]:.2f}%", (eps[0], y_hy[0]), textcoords="offset points", xytext=(6, 6),
                    fontsize=8.2, fontweight="bold", color=col)
        ax.annotate(f"{y_hy[-1]:.2f}%", (eps[-1], y_hy[-1]), textcoords="offset points", xytext=(-28, 7),
                    fontsize=8.2, fontweight="bold", color=col)

    _style_ax(ax)
    ax.set_xlabel("Nombre d'époques (K = 8)")
    ylabel = "Detection Rate — DR (%)" if metric == "DR" else "False Alarm Rate — FAR (%)"
    ax.set_ylabel(ylabel)
    ax.set_xticks([5, 10, 20, 30, 40, 50, 60])
    task_fr = "binaire" if task == "binary" else "multiclasse"
    metric_fr = "le taux de détection (DR)" if metric == "DR" else "le taux de fausses alertes (FAR)"
    ax.set_title(
        f"Figure {fig_num} — Effet du Nombre d'Époques sur {metric_fr} en Classification {task_fr.capitalize()} (K = 8)",
        fontsize=11.8, pad=10,
    )
    ax.legend(loc="best", fontsize=8.8, ncol=2)
    fig.tight_layout()
    _save(fig, filename)


# ---------------------------------------------------------------------------
# FIGS 15-17 : Matrices de Confusion Côte-à-Côte (CNN-LSTM vs Hybride + Règles)
# ---------------------------------------------------------------------------
def make_confusion_fig(
    res: dict[str, Any],
    dataset: str,
    fig_num: int,
    filename: str,
) -> None:
    cm_info = res["phase4"][dataset]["confusion_k8"]
    classes = cm_info["classes"]
    cm_dl = np.array(cm_info["cm_cnn_lstm"], dtype=int)
    cm_hy = np.array(cm_info["cm_hybrid"], dtype=int)
    n_c = len(classes)

    figsize = (16.4, 6.8) if n_c >= 8 else (14.2, 5.8)
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=300)

    for idx_ax, (ax, cm, title) in enumerate([
        (axes[0], cm_dl, "(a) CNN-LSTM seul (Halbouni, 5 ép., K=8)"),
        (axes[1], cm_hy, "(b) Hybride CNN-LSTM + Règles Expertes (5 ép., K=8)"),
    ]):
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = 100.0 * cm / row_sums
        im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xticks(np.arange(n_c))
        ax.set_yticks(np.arange(n_c))
        ax.set_xticklabels(classes, rotation=38, ha="right", fontsize=8.5)
        ax.set_yticklabels(classes, fontsize=8.5)
        ax.set_xlabel("Classe Prédite")
        if idx_ax == 0:
            ax.set_ylabel("Classe Réelle")

        fs_cell = 6.8 if n_c >= 8 else 8.2
        for i in range(n_c):
            for j in range(n_c):
                val = cm[i, j]
                pct = cm_pct[i, j]
                txt_col = "white" if pct > 52 else "#0F172A"
                label = f"{val:,}\n({pct:.1f}%)".replace(",", " ") if val > 0 else "0"
                ax.text(j, i, label, ha="center", va="center", color=txt_col, fontsize=fs_cell)

    fig.subplots_adjust(left=0.09, right=0.89, top=0.86, bottom=0.18, wspace=0.32)
    cbar_ax = fig.add_axes([0.91, 0.18, 0.018, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Taux normalisé par ligne (%)", fontsize=9.5)
    fig.suptitle(
        f"Figure {fig_num} — Matrices de Confusion Comparatives sur {DS_LABELS[dataset]} (5 époques, K = 8)",
        fontsize=12.5, fontweight="bold", y=0.97,
    )
    _save(fig, filename)


# ---------------------------------------------------------------------------
# FIG 18 : Preuve Anti-Surapprentissage (Courbes Train vs Val 60 époques + Dropout 0.2 vs 0.5)
# ---------------------------------------------------------------------------
def make_fig18_anti_overfitting(res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.2), dpi=300)
    ds_order = ["cicids2017", "unsw_nb15", "wsn_ds"]

    for col_idx, name in enumerate(ds_order):
        hist = res["phase5"][name]["multiclass"]["history"]
        eps = np.arange(1, len(hist["accuracy"]) + 1)

        # Rangée 0 : Accuracy Train vs Validation
        ax_acc = axes[0, col_idx]
        ax_acc.plot(eps, hist["accuracy"], color="#1D4ED8", lw=2.0, label="Train Accuracy")
        ax_acc.plot(eps, hist["val_accuracy"], color="#059669", lw=2.0, linestyle="--", label="Validation Accuracy")
        _style_ax(ax_acc)
        ax_acc.set_title(f"{DS_LABELS[name]} — Convergence Accuracy", fontsize=10.8)
        ax_acc.set_xlabel("Époque")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.legend(loc="lower right", fontsize=8.3)

        # Rangée 1 : Loss Train vs Validation
        ax_loss = axes[1, col_idx]
        ax_loss.plot(eps, hist["loss"], color="#DC2626", lw=2.0, label="Train Loss")
        ax_loss.plot(eps, hist["val_loss"], color="#D97706", lw=2.0, linestyle="--", label="Validation Loss")
        _style_ax(ax_loss)
        ax_loss.set_title(f"{DS_LABELS[name]} — Convergence Loss (Dropout 0.2 + BN)", fontsize=10.8)
        ax_loss.set_xlabel("Époque")
        ax_loss.set_ylabel("Cross-Entropy Loss")
        ax_loss.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        "Figure 18 — Contrôle du Surapprentissage sur 60 Époques (BatchNormalization + Dropout 0.2 + ReduceLROnPlateau, K = 8)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    _save(fig, "fig18_anti_overfitting_courbes.png")


# ---------------------------------------------------------------------------
# FIG 19 : Benchmark Global (Littérature vs Halbouni CNN-LSTM vs Hybride CyberGuard)
# ---------------------------------------------------------------------------
def make_fig19_global_benchmark(res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)
    ds_order = ["cicids2017", "unsw_nb15", "wsn_ds"]
    halbouni_ref = {
        "cicids2017": {"ACC": 99.64, "DR": 99.70, "FAR": 0.10},
        "unsw_nb15": {"ACC": 93.78, "DR": 94.53, "FAR": 6.00},
        "wsn_ds": {"ACC": 99.58, "DR": 97.77, "FAR": 0.24},
    }

    for ax, name in zip(axes, ds_order):
        k8 = next(r for r in res["phase4"][name]["kfold_table"] if r["K"] == 8)
        miles = res["phase5"][name]["binary"]["milestones"]
        best_hy = max(miles, key=lambda m: m["hybrid"]["ACC"])["hybrid"]

        models_lbl = [
            "Halbouni (2022)\nCNN-LSTM",
            "Notre CNN-LSTM\n(5 ép., K=8)",
            "Hybride + Règles\n(5 ép., K=8)",
            "Hybride + Règles\n(Optimal, K=8)",
        ]
        accs = [halbouni_ref[name]["ACC"], k8["bin_dl"]["ACC"], k8["bin_hyb"]["ACC"], best_hy["ACC"]]
        drs = [halbouni_ref[name]["DR"], k8["bin_dl"]["DR"], k8["bin_hyb"]["DR"], best_hy["DR"]]
        fars = [halbouni_ref[name]["FAR"], k8["bin_dl"]["FAR"], k8["bin_hyb"]["FAR"], best_hy["FAR"]]

        x = np.arange(len(models_lbl))
        w = 0.27
        b1 = ax.bar(x - w, accs, width=w, color="#1D4ED8", label="ACC (%)")
        b2 = ax.bar(x, drs, width=w, color="#059669", label="DR (%)")
        b3 = ax.bar(x + w, fars, width=w, color="#DC2626", label="FAR (%)")

        for b_idx, bars in enumerate((b1, b2, b3)):
            y_off = 3.2 if b_idx == 0 else (0.9 if b_idx == 1 else 1.2)
            for bar in bars:
                val = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, val + y_off, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=6.9, fontweight="bold",
                        color="#1E3A8A" if b_idx == 0 else ("#065F46" if b_idx == 1 else "#991B1B"))

        _style_ax(ax)
        ax.set_title(f"{DS_LABELS[name]} — Benchmark Binaire", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(models_lbl, fontsize=8.0)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Pourcentage (%)")
        ax.legend(loc="center right", fontsize=8.2)

    fig.suptitle(
        "Figure 19 — Benchmark Comparatif Global : Halbouni CNN-LSTM vs Innovation CyberGuard (CNN-LSTM + Règles Expertes)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save(fig, "fig19_benchmark_global_innovation.png")


def main() -> None:
    if not RESULTS_JSON.exists():
        raise FileNotFoundError(f"Fichier de résultats introuvable : {RESULTS_JSON}")
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)

    print("Génération des 19 figures améliorées (300 DPI)...", flush=True)
    make_fig01_methodology()
    make_fig02_architecture()
    make_fig03_math_cnn_lstm()
    make_fig04_cleaning_and_features(res)

    make_kfold_per_class_fig(res, "cicids2017", "DR", 5, "fig05_kfold_dr_cicids2017.png")
    make_kfold_per_class_fig(res, "cicids2017", "FAR", 6, "fig06_kfold_far_cicids2017.png")
    make_kfold_per_class_fig(res, "unsw_nb15", "DR", 7, "fig07_kfold_dr_unsw_nb15.png")
    make_kfold_per_class_fig(res, "unsw_nb15", "FAR", 8, "fig08_kfold_far_unsw_nb15.png")
    make_kfold_per_class_fig(res, "wsn_ds", "DR", 9, "fig09_kfold_dr_wsn_ds.png")
    make_kfold_per_class_fig(res, "wsn_ds", "FAR", 10, "fig10_kfold_far_wsn_ds.png")

    make_epoch_fig(res, "binary", "DR", 11, "fig11_epochs_dr_binary.png")
    make_epoch_fig(res, "binary", "FAR", 12, "fig12_epochs_far_binary.png")
    make_epoch_fig(res, "multiclass", "DR", 13, "fig13_epochs_dr_multiclass.png")
    make_epoch_fig(res, "multiclass", "FAR", 14, "fig14_epochs_far_multiclass.png")

    make_confusion_fig(res, "cicids2017", 15, "fig15_confusion_matrix_cicids2017.png")
    make_confusion_fig(res, "unsw_nb15", 16, "fig16_confusion_matrix_unsw_nb15.png")
    make_confusion_fig(res, "wsn_ds", 17, "fig17_confusion_matrix_wsn_ds.png")

    make_fig18_anti_overfitting(res)
    make_fig19_global_benchmark(res)
    print(f"19 figures générées avec succès dans {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
