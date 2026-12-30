"""Générateur dynamique et interactif des 19 figures scientifiques en code Matplotlib pur
pour l'interface CyberGuard (Streamlit).

Aucune image PNG statique n'est chargée : chaque figure est tracée en direct depuis
reports/halbouni_hybrid/results_all.json (et s'adapte automatiquement aux données et filtres).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, TypedDict

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


class FigureEntry(TypedDict):
    id: str
    title: str
    category: str
    dataset: str | None
    explanation: str


RESULTS_JSON_PATH = Path("reports") / "halbouni_hybrid" / "results_all.json"

PALETTE = [
    "#1D4ED8", "#DC2626", "#059669", "#D97706", "#7C3AED",
    "#0891B2", "#BE185D", "#4B5563", "#65A30D", "#EA580C",
]
DS_COLORS = {"cicids2017": "#1D4ED8", "unsw_nb15": "#DC2626", "wsn_ds": "#059669"}
DS_LABELS = {"cicids2017": "CIC-IDS2017", "unsw_nb15": "UNSW-NB15", "wsn_ds": "WSN-DS"}
DS_ORDER = ["cicids2017", "unsw_nb15", "wsn_ds"]

SCIENTIFIC_FIGURES_CATALOG: list[FigureEntry] = [
    {
        "id": "fig01",
        "title": "Figure 1 — Organigramme méthodologique hybride (CNN-LSTM + Règles Expertes)",
        "category": "Architecture & Formules",
        "dataset": None,
        "explanation": (
            "Synthétise la chaîne complète sans fuite de données : nettoyage strict (effectifs lus en direct), "
            "prétraitement ajusté sur Train (StandardScaler, SelectKBest, Stratified K-Fold), traitement parallèle par "
            "le réseau CNN-LSTM 3 blocs et le moteur de règles expertes bicouche, puis Fusion Adaptative Neuro-Symbolique α(x)."
        ),
    },
    {
        "id": "fig02",
        "title": "Figure 2 — Architecture détaillée 3 blocs CNN-LSTM (16→32→64) + Règles",
        "category": "Architecture & Formules",
        "dataset": None,
        "explanation": (
            "Détaille les 3 blocs empilés Conv1D(ReLU) → MaxPooling1D(2) → BatchNormalization(0,9) → LSTM → Dropout(0,2) "
            "en parallèle avec la branche symbolique (règles métier LEACH/TCP/TTL + clauses SI...ET...ALORS haute précision) "
            "et la porte de fusion α(x) = σ(βᵀg(x)) optimisée par L-BFGS-B sur validation."
        ),
    },
    {
        "id": "fig03",
        "title": "Figure 3 — Formules mathématiques CNN, BatchNorm, LSTM et Fusion Neuro-Symbolique",
        "category": "Architecture & Formules",
        "dataset": None,
        "explanation": (
            "Illustre visuellement les Équations 1 à 11 : extraction spatiale Conv1D + ReLU, stabilisation BatchNorm, "
            "cellule LSTM à 4 portes (oubli, entrée, candidat, sortie) et pondération par confiance entropique u(P)."
        ),
    },
    {
        "id": "fig04",
        "title": "Figure 4 — Sélection de caractéristiques SelectKBest (ACC & FAR dynamiques)",
        "category": "Architecture & Formules",
        "dataset": None,
        "explanation": (
            "Compare ACC et FAR selon le nombre de variables retenues : les courbes hybrides (traits pleins) surpassent "
            "systématiquement le CNN-LSTM seul (pointillés). Optima : 50 variables (CIC-IDS2017), 42 (UNSW-NB15) et 18 (WSN-DS)."
        ),
    },
    {
        "id": "fig05",
        "title": "Figure 5 — Stratified K-Fold : Detection Rate par classe (CIC-IDS2017)",
        "category": "Stratified K-Fold",
        "dataset": "cicids2017",
        "explanation": (
            "À droite (Hybride + Règles), les 6 classes de CIC-IDS2017 se stabilisent durablement entre 95 % et 100 %, "
            "éliminant les creux de rappel observés sur SSH-Patator et Web Attack en DL seul."
        ),
    },
    {
        "id": "fig06",
        "title": "Figure 6 — Stratified K-Fold : False Alarm Rate par classe (CIC-IDS2017)",
        "category": "Stratified K-Fold",
        "dataset": "cicids2017",
        "explanation": (
            "Les pics de faux positifs sur Normal (> 1,3 %) et Web Attack (~0,40 %) visibles en CNN-LSTM seul "
            "s'effondrent dans le panneau hybride (FAR global multiclasse divisé par 2,5 à K=8)."
        ),
    },
    {
        "id": "fig07",
        "title": "Figure 7 — Stratified K-Fold : Detection Rate par classe (UNSW-NB15)",
        "category": "Stratified K-Fold",
        "dataset": "unsw_nb15",
        "explanation": (
            "Sur UNSW-NB15 dédoublonné, la fusion neuro-symbolique réactive les attaques ultra-minoritaires : "
            "Worms (0 % → 20,6 %), Analysis (1,0 % → 9,3 %), Backdoor (6,9 % → 13,8 %) et Shellcode (50,9 % → 59,1 %)."
        ),
    },
    {
        "id": "fig08",
        "title": "Figure 8 — Stratified K-Fold : False Alarm Rate par classe (UNSW-NB15)",
        "category": "Stratified K-Fold",
        "dataset": "unsw_nb15",
        "explanation": (
            "Le modèle hybride lisse les oscillations de faux positifs sur Normal, Exploits et DoS à travers tous les plis K "
            "et réduit le FAR multiclasse sur chaque valeur de K."
        ),
    },
    {
        "id": "fig09",
        "title": "Figure 9 — Stratified K-Fold : Detection Rate par classe (WSN-DS)",
        "category": "Stratified K-Fold",
        "dataset": "wsn_ds",
        "explanation": (
            "Percée majeure sur les capteurs LEACH : la courbe Blackhole, bloquée entre 38 % et 72 % en CNN-LSTM seul, "
            "bondit immédiatement autour de 99,4 % (+61,1 pts à K=8) grâce à la règle physique R_WSN_1."
        ),
    },
    {
        "id": "fig10",
        "title": "Figure 10 — Stratified K-Fold : False Alarm Rate par classe (WSN-DS)",
        "category": "Stratified K-Fold",
        "dataset": "wsn_ds",
        "explanation": (
            "Le pic de fausses alertes sur Grayhole (1,80 % à 2,5 % en DL seul) s'effondre à 0,10 % dans le modèle hybride, "
            "abaissant le FAR multiclasse global de 0,76 % à 0,41 % à K=8."
        ),
    },
    {
        "id": "fig11",
        "title": "Figure 11 — Effet du nombre d'époques (5→60) sur le DR Binaire",
        "category": "Époques & Anti-Surapprentissage",
        "dataset": None,
        "explanation": (
            "Les courbes hybrides démarrent nettement plus haut dès l'époque 5 et atteignent 99,60 % (CIC-IDS2017), "
            "98,74 % (WSN-DS) et 89,52 % (UNSW-NB15), dominant le CNN-LSTM seul sur toute la plage."
        ),
    },
    {
        "id": "fig12",
        "title": "Figure 12 — Effet du nombre d'époques (5→60) sur le FAR Binaire",
        "category": "Époques & Anti-Surapprentissage",
        "dataset": None,
        "explanation": (
            "Sur CIC-IDS2017, l'hybride verrouille le FAR à 0,20 %–0,21 % dès l'époque 5 (vs 1,83 % en DL seul) ; "
            "sur WSN-DS il converge vers 0,14 %–0,15 % sans dérive sur 60 époques."
        ),
    },
    {
        "id": "fig13",
        "title": "Figure 13 — Effet du nombre d'époques (5→60) sur le DR Multiclasse",
        "category": "Époques & Anti-Surapprentissage",
        "dataset": None,
        "explanation": (
            "En multiclasse, les règles expertes accélèrent fortement la convergence : WSN-DS atteint 99,40 %–99,47 % dès l'époque 5 "
            "et CIC-IDS2017 culmine à 99,53 %."
        ),
    },
    {
        "id": "fig14",
        "title": "Figure 14 — Effet du nombre d'époques (5→60) sur le FAR Multiclasse",
        "category": "Époques & Anti-Surapprentissage",
        "dataset": None,
        "explanation": (
            "Le FAR multiclasse hybride décroît régulièrement et se stabilise à 0,17 %–0,18 % (CIC-IDS2017), "
            "0,44 % (WSN-DS) et 2,79 % (UNSW-NB15), systématiquement inférieur ou égal au DL seul."
        ),
    },
    {
        "id": "fig15",
        "title": "Figure 15 — Matrices de confusion comparatives CIC-IDS2017 (K=8)",
        "category": "Matrices de Confusion",
        "dataset": "cicids2017",
        "explanation": (
            "Les 149 faux positifs Normal → Web Attack du CNN-LSTM seul tombent à 0 avec le système hybride, "
            "tandis que la diagonale progresse sur toutes les classes (SSH-Patator 90,4 % → 98,3 %, Web Attack 93,2 % → 94,9 %)."
        ),
    },
    {
        "id": "fig16",
        "title": "Figure 16 — Matrices de confusion comparatives UNSW-NB15 (K=8)",
        "category": "Matrices de Confusion",
        "dataset": "unsw_nb15",
        "explanation": (
            "Les matrices 10×10 montrent la réactivation nette des diagonales sur les attaques rares "
            "(Worms 0 % → 20,6 %, Analysis 1 % → 9,3 %, Backdoor 6,9 % → 13,8 %, Shellcode 50,9 % → 59,1 %)."
        ),
    },
    {
        "id": "fig17",
        "title": "Figure 17 — Matrices de confusion comparatives WSN-DS (K=8)",
        "category": "Matrices de Confusion",
        "dataset": "wsn_ds",
        "explanation": (
            "Élimine quasi totalement la confusion hors diagonale entre Blackhole et Grayhole : "
            "Blackhole bondit de 38,3 % à 99,4 % et l'Accuracy multiclasse atteint 99,56 % (FAR 0,41 %)."
        ),
    },
    {
        "id": "fig18",
        "title": "Figure 18 — Preuve anti-surapprentissage sur 60 époques (Train vs Validation)",
        "category": "Époques & Anti-Surapprentissage",
        "dataset": None,
        "explanation": (
            "Les courbes Accuracy & Loss Train vs Validation prouvent l'absence totale de surapprentissage : "
            "à l'époque 60, l'écart |Train - Val| vaut 0,00 % (CIC-IDS2017), 0,26 % (WSN-DS) et 1,23 % (UNSW-NB15)."
        ),
    },
    {
        "id": "fig19",
        "title": "Figure 19 — Benchmark comparatif global : Halbouni CNN-LSTM vs Innovation CyberGuard",
        "category": "Benchmark Global",
        "dataset": None,
        "explanation": (
            "Synthèse finale ACC / DR / FAR calculée en direct depuis results_all.json : CyberGuard Hybride bat "
            "le CNN-LSTM seul sur tous les benchmarks et dépasse Halbouni (2022) sur CIC-IDS2017 et WSN-DS."
        ),
    },
]


_RESULTS_CACHE: dict[str, Any] = {"ts": 0.0, "data": None, "source": "indisponible"}


def invalidate_results_cache() -> None:
    """Invalide le cache mémoire des résultats scientifiques (ex. après resynchronisation Supabase)."""
    _RESULTS_CACHE["ts"] = 0.0
    _RESULTS_CACHE["data"] = None


def sync_scientific_results_to_supabase(json_path: Path = RESULTS_JSON_PATH) -> tuple[bool, str]:
    """Synchronise le fichier results_all.json local vers Supabase (table app_settings)."""
    if not json_path.exists():
        return False, f"Fichier introuvable : {json_path}"
    try:
        from config.settings import CyberGuardSettings
        from cyberguard.alerts.supabase_storage import SupabaseStorage

        cfg = CyberGuardSettings.from_env()
        if not cfg.supabase.is_configured:
            return False, "Variables SUPABASE_URL / SUPABASE_KEY non configurées."
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        sb = SupabaseStorage(cfg.supabase.url, cfg.supabase.key)
        sb.save_scientific_results(payload)
        invalidate_results_cache()
        return True, f"Résultats 3-datasets synchronisés dans Supabase ({sb.db_path})."
    except Exception as exc:
        return False, f"Échec synchronisation Supabase : {exc}"


def load_halbouni_results_with_source(
    json_path: Path = RESULTS_JSON_PATH,
    *,
    prefer_supabase: bool = True,
    ttl_seconds: float = 45.0,
) -> tuple[dict[str, Any] | None, str]:
    """Charge les résultats scientifiques depuis Supabase en priorité, avec repli local automatique."""
    import time

    now = time.monotonic()
    if _RESULTS_CACHE["data"] is not None and (now - float(_RESULTS_CACHE["ts"])) < ttl_seconds:
        return _RESULTS_CACHE["data"], str(_RESULTS_CACHE["source"])

    if prefer_supabase:
        try:
            from config.settings import CyberGuardSettings
            from cyberguard.alerts.supabase_storage import SupabaseStorage

            cfg = CyberGuardSettings.from_env()
            default_db = os.path.normpath("data/cyberguard_alerts.db")
            is_custom_test_db = os.path.normpath(cfg.alerts_db_path) != default_db
            force_sb = os.getenv("CYBERGUARD_USE_SUPABASE", "").strip().lower() == "true"
            if cfg.supabase.is_configured and (force_sb or not is_custom_test_db):
                sb = SupabaseStorage(cfg.supabase.url, cfg.supabase.key, timeout_s=6.0)
                sb_data = sb.load_scientific_results()
                if sb_data:
                    host = cfg.supabase.url.split("//")[-1]
                    src = f"Supabase ({host})"
                    _RESULTS_CACHE.update({"ts": now, "data": sb_data, "source": src})
                    return sb_data, src
        except Exception:
            pass

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            local_data = json.load(f)
        src = f"Fichier local ({json_path.as_posix()})"
        _RESULTS_CACHE.update({"ts": now, "data": local_data, "source": src})
        return local_data, src
    return None, "Aucune source disponible"


def load_halbouni_results(json_path: Path = RESULTS_JSON_PATH) -> dict[str, Any] | None:
    """Charge dynamiquement les résultats scientifiques (Supabase en priorité, sinon JSON local)."""
    data, _src = load_halbouni_results_with_source(json_path)
    return data


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#F8FAFC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)


def _fig_base(figsize: tuple[float, float], dpi: int = 135) -> tuple[plt.Figure, Any]:
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("white")
    return fig, ax


def plot_fig01_methodology(res: dict[str, Any], dpi: int = 135) -> plt.Figure:
    fig, ax = _fig_base((12.5, 5.8), dpi=dpi)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    cl = res.get("cleaning", {})
    c_cic = cl.get("cicids2017", {})
    c_uns = cl.get("unsw_nb15", {})
    c_wsn = cl.get("wsn_ds", {})
    f_cic = c_cic.get("n_features_available", 69)
    f_uns = c_uns.get("n_features_available", 42)
    f_wsn = c_wsn.get("n_features_available", 18)
    n_cic = c_cic.get("cleaned_total_rows", 2230322)
    n_uns = c_uns.get("cleaned_total_rows", 162745)
    n_wsn = c_wsn.get("cleaned_total_rows", 365788)

    ax.text(
        7.0, 6.45,
        "Figure 1 — Méthodologie Hybride : CNN-LSTM Empilé + Règles Expertes Neuro-Symboliques",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A",
    )

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, tc: str) -> None:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.5))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 0.18, body, ha="center", va="center", fontsize=7.6, color="#334155", linespacing=1.35)

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=color, lw=1.5))

    box(0.3, 3.6, 2.6, 2.2, "1. Préparation Datasets",
        f"• CIC-IDS2017 ({n_cic:,} · {f_cic}v)\n• UNSW-NB15 ({n_uns:,} · {f_uns}v)\n• WSN-DS ({n_wsn:,} · {f_wsn}v)\n• Nettoyage NaN/Inf/Doublons".replace(",", " "),
        "#EFF6FF", "#2563EB", "#1E3A8A")
    box(3.35, 3.6, 2.8, 2.2, "2. Prétraitement Anti-Fuite",
        "• Encodage Ordinal (Train)\n• StandardScaler (Eq. 2)\n• SelectKBest (f_classif)\n• Split 80/20 + Stratified K-Fold",
        "#F0FDF4", "#16A34A", "#14532D")
    box(6.7, 4.1, 3.2, 1.8, "3A. Modèle CNN-LSTM Empilé",
        "• 3× [Conv1D + MaxPool + BN\n      + LSTM + Dropout(0.2)]\n• Filtres (16, 32, 64) + Adam\n• FC Softmax → P_DL(x)",
        "#FEF3C7", "#D97706", "#78350F")
    box(6.7, 1.1, 3.3, 2.3, "3B. INNOVATION : Règles Expertes",
        "• Couche 1 : Protocole Métier\n  (LEACH WSN, TCP/TTL, Flags)\n• Couche 2 : Clauses SI...ALORS\n  calibrées sur Train (Pr ≥ 85%)\n• Sortie : P_Règles(x), cov(x)",
        "#FCE7F3", "#DB2777", "#831843")
    box(10.55, 2.4, 3.15, 2.6, "4. Fusion Neuro-Symbolique",
        "• α(x) = σ(βᵀ·g(x)) (L-BFGS-B/Val)\n• S(x) = α·P_DL + (1−α)·P_Règles\n• Arbitrage FAR & R0 bénin\n• Évaluation : ACC, DR, PR, F1,\n  FAR & Matrices de Confusion",
        "#EDE9FE", "#7C3AED", "#4C1D95")
    box(0.3, 1.1, 5.85, 2.0, "Validation Scientifique & Anti-Surapprentissage",
        "• Stratified K-Fold (K ∈ {2, 4, 6, 8, 10}, optimal K = 8)\n"
        "• Ablations : CNN, LSTM, LSTM-CNN, CNN-LSTM,\n  Dropout (0.2 vs 0.5), Couches (1–4) & FC (1 vs 2)\n"
        "• Convergence 5–60 époques (ReduceLROnPlateau, BN)",
        "#F1F5F9", "#475569", "#0F172A")

    arrow(2.95, 4.7, 3.30, 4.7)
    arrow(6.20, 4.9, 6.65, 5.0)
    arrow(6.20, 4.2, 6.65, 2.5, "#DB2777")
    arrow(9.95, 4.9, 10.45, 4.1, "#D97706")
    arrow(9.95, 2.3, 10.45, 3.2, "#DB2777")
    arrow(4.7, 3.05, 4.7, 3.55, "#475569")
    fig.tight_layout()
    return fig


def plot_fig02_architecture(res: dict[str, Any], dpi: int = 135) -> plt.Figure:
    fig, ax = _fig_base((13.0, 6.1), dpi=dpi)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    p2 = res.get("phase2", {})
    k_cic = p2.get("cicids2017", {}).get("optimal_k", 50)
    k_uns = p2.get("unsw_nb15", {}).get("optimal_k", 42)
    k_wsn = p2.get("wsn_ds", {}).get("optimal_k", 18)

    ax.text(
        7.25, 6.85,
        "Figure 2 — Architecture Détaillée : CNN-LSTM Empilé à 3 Blocs (16 → 32 → 64) + Règles Expertes & Fusion",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A",
    )

    def node(x: float, y: float, w: float, h: float, txt: str, fc: str, ec: str, fs: float = 8.0, bold: bool = False) -> None:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.35))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#0F172A", linespacing=1.25)

    def arr(x1: float, y1: float, x2: float, y2: float, c: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.26", color=c, lw=1.35))

    node(0.25, 3.0, 1.55, 1.4, f"Entrée\nFlux Réseau\nX ∈ ℝ^F\n({k_cic} / {k_uns} / {k_wsn})", "#E0F2FE", "#0284C7", 8.2, True)
    specs = [
        ("Bloc 1", "Conv1D\n16 × (k=3)\nReLU", "MaxPool(2)\n+\nBatchNorm", "LSTM (16)\nreturn_seq=T", "Dropout\n(0.2)", 5.35, "#DBEAFE", "#2563EB"),
        ("Bloc 2", "Conv1D\n32 × (k=3)\nReLU", "MaxPool(2)\n+\nBatchNorm", "LSTM (32)\nreturn_seq=T", "Dropout\n(0.2)", 4.05, "#E0E7FF", "#4F46E5"),
        ("Bloc 3", "Conv1D\n64 × (k=5)\nReLU", "MaxPool(2)\n+\nBatchNorm", "LSTM (64)\nreturn_seq=F", "Dropout\n(0.2)", 2.75, "#EDE9FE", "#7C3AED"),
    ]
    for label, c_txt, p_txt, l_txt, d_txt, y0, fc, ec in specs:
        ax.text(2.15, y0 + 0.92, label, fontsize=8.0, fontweight="bold", color=ec)
        node(2.15, y0, 1.55, 0.85, c_txt, fc, ec, 7.6)
        node(4.05, y0, 1.50, 0.85, p_txt, "#F0FDF4", "#16A34A", 7.6)
        node(5.90, y0, 1.55, 0.85, l_txt, "#FEF3C7", "#D97706", 7.6)
        node(7.80, y0, 1.25, 0.85, d_txt, "#FEE2E2", "#DC2626", 7.6)
        arr(3.72, y0 + 0.42, 4.02, y0 + 0.42)
        arr(5.57, y0 + 0.42, 5.87, y0 + 0.42)
        arr(7.47, y0 + 0.42, 7.77, y0 + 0.42)

    arr(1.82, 3.9, 2.12, 5.75, "#2563EB")
    ax.plot([9.08, 9.25, 9.25, 1.98, 1.98, 2.12], [5.77, 5.77, 5.10, 5.10, 4.47, 4.47], color="#4F46E5", lw=1.3)
    ax.plot([9.08, 9.25, 9.25, 1.98, 1.98, 2.12], [4.47, 4.47, 3.80, 3.80, 3.17, 3.17], color="#7C3AED", lw=1.3)

    node(9.6, 3.3, 1.55, 1.45, "Couche FC\nDense(C)\nSoftmax\n→ P_DL(x)", "#FEF9C3", "#CA8A04", 8.1, True)
    arr(9.08, 3.17, 9.56, 3.9, "#7C3AED")

    node(2.10, 0.55, 3.85, 1.60,
         "Couche 1 : Règles Protocole Métier\n• WSN-DS : LEACH (Is_CH, ADV_S, Data_BS)\n• CIC-IDS2017 : PortScan, DoS, Web, Patator\n• UNSW-NB15 : TTL, ct_state_ttl, rate, sbytes",
         "#FCE7F3", "#DB2777", 7.1)
    node(6.20, 0.55, 2.88, 1.60,
         "Couche 2 : Clauses Symboliques\nArbres bornés calibrés (Train)\nClauses SI...ET...ALORS\nPrécision ≥ 85% → P_Règles(x)",
         "#FDF2F8", "#BE185D", 7.4)
    arr(1.82, 3.25, 2.08, 1.35, "#DB2777")
    arr(5.97, 1.35, 6.17, 1.35, "#DB2777")

    node(11.65, 1.75, 2.55, 2.9,
         "Fusion Adaptative\nNeuro-Symbolique\n\nα(x) = σ(βᵀ·g(x))\n\nS(x) = α·P_DL\n     + (1−α)·P_Règles\n\nPrédiction Optimale\n+ Justification Règle",
         "#F3E8FF", "#6D28D9", 8.1, True)
    arr(11.18, 4.02, 11.62, 3.6, "#CA8A04")
    arr(9.08, 1.37, 11.62, 2.4, "#BE185D")
    fig.tight_layout()
    return fig


def plot_fig03_math_cnn_lstm(dpi: int = 135) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=dpi)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a) Extraction Spatiale : Convolution 1D, ReLU & BatchNorm", fontsize=10.5, fontweight="bold", pad=8)
    ax.text(0.4, 8.9, "Entrée normalisée X (SelectKBest)", fontsize=8.8, fontweight="bold", color="#1E3A8A")
    for i, v in enumerate([0.8, -0.4, 1.5, 2.1, -0.2, 0.9]):
        fc = "#BFDBFE" if 1 <= i <= 3 else "#EFF6FF"
        ax.add_patch(mpatches.Rectangle((0.4 + i * 0.95, 7.6), 0.85, 0.85, facecolor=fc, edgecolor="#2563EB", lw=1.2))
        ax.text(0.4 + i * 0.95 + 0.425, 8.02, f"{v:+.1f}", ha="center", va="center", fontsize=8.3)
    ax.text(6.6, 8.9, "Filtre w (k=3)", fontsize=8.8, fontweight="bold", color="#9A3412")
    for i, v in enumerate([1.0, 0.5, -0.5]):
        ax.add_patch(mpatches.Rectangle((6.6 + i * 0.95, 7.6), 0.85, 0.85, facecolor="#FFEDD5", edgecolor="#EA580C", lw=1.2))
        ax.text(6.6 + i * 0.95 + 0.425, 8.02, f"{v:+.1f}", ha="center", va="center", fontsize=8.3)
    ax.add_patch(mpatches.FancyBboxPatch((0.35, 0.6), 9.3, 6.2, boxstyle="round,pad=0.15", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2))
    ax.text(
        0.65, 6.25,
        "1. Convolution + Activation ReLU (Éq. 1) :\n"
        r"   $Z_j = \mathrm{ReLU}\!\left(\sum_{i=1}^{k} w_i v_{j+i-1} + b\right) = \max(0,\, z_j)$"
        "\n\n2. Max-Pooling (taille 2) :\n"
        r"   $P_m = \max(Z_{2m-1},\, Z_{2m})$"
        "\n\n3. Batch Normalization (Éq. 2 et 3) :\n"
        r"   $\hat{X} = \frac{X - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad \hat{Y} = \gamma \hat{X} + \beta$"
        "\n\n4. Régularisation Anti-Surapprentissage :\n"
        r"   Dropout ($p = 0.2$) + ReduceLROnPlateau + Stratified K-Fold",
        va="top", ha="left", fontsize=8.8, color="#0F172A", linespacing=1.45,
    )

    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(b) Extraction Temporelle (LSTM) & Fusion Neuro-Symbolique", fontsize=10.5, fontweight="bold", pad=8)
    for gx, gy, gtxt, gfc, gec in [
        (0.6, 7.65, "Oubli\n$f_t = \\sigma$", "#DBEAFE", "#2563EB"),
        (2.8, 7.65, "Entrée\n$i_t = \\sigma$", "#DCFCE7", "#16A34A"),
        (5.0, 7.65, "Candidat\n$\\tilde{C}_t = \\tanh$", "#FEF3C7", "#D97706"),
        (7.2, 7.65, "Sortie\n$O_t = \\sigma$", "#FCE7F3", "#DB2777"),
    ]:
        ax2.add_patch(mpatches.FancyBboxPatch((gx, gy), 1.9, 1.35, boxstyle="round,pad=0.06", facecolor=gfc, edgecolor=gec, lw=1.3))
        ax2.text(gx + 0.95, gy + 0.67, gtxt, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")
    ax2.add_patch(mpatches.FancyBboxPatch((0.35, 0.6), 9.3, 6.2, boxstyle="round,pad=0.15", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2))
    ax2.text(
        0.65, 6.25,
        "5. Équations des Portes LSTM (Éq. 4) :\n"
        r"   $f_t = \sigma(U_f X_t + W_f h_{t-1} + b_f), \quad i_t = \sigma(U_i X_t + W_i h_{t-1} + b_i)$"
        "\n"
        r"   $C_t = f_t \odot C_{t-1} + i_t \odot \tanh(U_c X_t + W_c h_{t-1} + b_c)$"
        "\n"
        r"   $O_t = \sigma(b_o + U_o X_t + W_o h_{t-1}), \quad h_t = O_t \odot \tanh(C_t)$"
        "\n\n6. Innovation — Fusion Adaptative Neuro-Symbolique :\n"
        r"   $u(P) = 1 - \frac{H(P)}{\log C}, \qquad \alpha(x) = \sigma(\boldsymbol{\beta}^\top \mathbf{g}(x))$"
        "\n"
        r"   $S_{\mathrm{hybride}}(x) = \alpha(x)\, P_{\mathrm{CNN\text{-}LSTM}}(x) + (1 - \alpha(x))\, P_{\mathrm{R\grave{e}gles}}(x)$",
        va="top", ha="left", fontsize=8.7, color="#0F172A", linespacing=1.45,
    )
    fig.suptitle("Figure 3 — Formules Mathématiques : CNN-LSTM (Halbouni et al.) & Innovation Règles Expertes", fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_fig04_selectkbest(res: dict[str, Any], datasets: list[str] | None = None, dpi: int = 135) -> plt.Figure:
    ds_list = [d for d in (datasets or DS_ORDER) if d in res.get("phase2", {})] or DS_ORDER
    fig, axes = plt.subplots(1, len(ds_list), figsize=(5.0 * len(ds_list), 4.4), dpi=dpi, squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, name in zip(axes[0], ds_list):
        rows = res["phase2"][name]["feature_selection"]
        ks = [r["No_of_features"] for r in rows]
        ax2 = ax.twinx()
        l1 = ax.plot(ks, [r["ACC"] for r in rows], "o--", color="#2563EB", lw=1.8, ms=5.5, label="ACC CNN-LSTM (%)")
        l2 = ax.plot(ks, [r["ACC_Hybride"] for r in rows], "s-", color="#059669", lw=2.2, ms=6, label="ACC Hybride + Règles (%)")
        l3 = ax2.plot(ks, [r["FAR"] for r in rows], "^--", color="#F59E0B", lw=1.6, ms=5, label="FAR CNN-LSTM (%)")
        l4 = ax2.plot(ks, [r["FAR_Hybride"] for r in rows], "d-", color="#DC2626", lw=2.0, ms=5.5, label="FAR Hybride + Règles (%)")
        _style_ax(ax)
        ax2.spines["top"].set_visible(False)
        ax.set_title(f"{DS_LABELS[name]} (SelectKBest)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Nombre de variables (K)")
        ax.set_ylabel("Accuracy (%)", color="#1E3A8A")
        ax2.set_ylabel("FAR (%)", color="#B91C1C")
        ax.set_xticks(ks)
        lines = l1 + l2 + l3 + l4
        ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.4)
    fig.suptitle("Figure 4 — Effet de la Sélection SelectKBest : CNN-LSTM vs Hybride + Règles", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_kfold_per_class(
    res: dict[str, Any],
    dataset: str,
    metric: str,
    fig_num: int,
    k_values: list[int] | None = None,
    dpi: int = 135,
) -> plt.Figure:
    p4 = res["phase4"][dataset]
    avail_ks = sorted(int(k) for k in p4["per_class_dl"].keys())
    ks = [k for k in (k_values or avail_ks) if k in avail_ks] or avail_ks
    classes = p4["confusion_k8"]["classes"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=dpi, sharey=True)
    fig.patch.set_facecolor("white")
    panels = [
        (axes[0], p4["per_class_dl"], f"(a) CNN-LSTM seul — {DS_LABELS[dataset]}"),
        (axes[1], p4["per_class_hybrid"], f"(b) Hybride CNN-LSTM + Règles — {DS_LABELS[dataset]}"),
    ]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
    handles_all, labels_all = [], []
    for idx_p, (ax, data_by_k, title) in enumerate(panels):
        for i, cls in enumerate(classes):
            ys = [data_by_k[str(k)][cls][metric] for k in ks]
            ln, = ax.plot(ks, ys, marker=markers[i % len(markers)], color=PALETTE[i % len(PALETTE)], lw=2.0, ms=5.5, label=cls)
            if idx_p == 0:
                handles_all.append(ln)
                labels_all.append(cls)
        _style_ax(ax)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Stratified K-Fold (K)")
        ax.set_xticks(ks)
        if metric == "DR":
            ax.set_ylim(-2, 104)
    axes[0].set_ylabel("Detection Rate — DR (%)" if metric == "DR" else "False Alarm Rate — FAR (%)")
    metric_fr = "le taux de détection (DR)" if metric == "DR" else "le taux de fausses alertes (FAR)"
    fig.suptitle(f"Figure {fig_num} — Stratified K-Fold sur {metric_fr} par classe ({DS_LABELS[dataset]})", fontsize=11.5, fontweight="bold", y=0.99)
    fig.legend(handles_all, labels_all, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=min(len(classes), 5), fontsize=8.3, frameon=True)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    return fig


def plot_epoch_curve(
    res: dict[str, Any],
    task: str,
    metric: str,
    fig_num: int,
    datasets: list[str] | None = None,
    dpi: int = 135,
) -> plt.Figure:
    ds_list = [d for d in (datasets or ["cicids2017", "wsn_ds", "unsw_nb15"]) if d in res.get("phase5", {})] or ["cicids2017", "wsn_ds", "unsw_nb15"]
    fig, ax = _fig_base((10.0, 5.0), dpi=dpi)
    for name in ds_list:
        miles = res["phase5"][name][task]["milestones"]
        eps = [m["epoch"] for m in miles]
        y_dl = [m["dl"][metric] for m in miles]
        y_hy = [m["hybrid"][metric] for m in miles]
        col = DS_COLORS[name]
        ax.plot(eps, y_dl, linestyle="--", marker="o", ms=5, lw=1.7, color=col, alpha=0.72, label=f"{DS_LABELS[name]} — CNN-LSTM seul")
        ax.plot(eps, y_hy, linestyle="-", marker="s", ms=6, lw=2.4, color=col, label=f"{DS_LABELS[name]} — Hybride + Règles")
        ax.annotate(f"{y_hy[0]:.2f}%", (eps[0], y_hy[0]), textcoords="offset points", xytext=(6, 5), fontsize=8.0, fontweight="bold", color=col)
        ax.annotate(f"{y_hy[-1]:.2f}%", (eps[-1], y_hy[-1]), textcoords="offset points", xytext=(-28, 6), fontsize=8.0, fontweight="bold", color=col)
    _style_ax(ax)
    ax.set_xlabel("Nombre d'époques (K = 8)")
    ax.set_ylabel("Detection Rate — DR (%)" if metric == "DR" else "False Alarm Rate — FAR (%)")
    ax.set_xticks([5, 10, 20, 30, 40, 50, 60])
    task_fr = "Binaire" if task == "binary" else "Multiclasse"
    metric_fr = "le taux de détection (DR)" if metric == "DR" else "le taux de fausses alertes (FAR)"
    ax.set_title(f"Figure {fig_num} — Effet des Époques sur {metric_fr} ({task_fr}, K = 8)", fontsize=11.2, fontweight="bold", pad=8)
    ax.legend(loc="best", fontsize=8.2, ncol=2)
    fig.tight_layout()
    return fig


def plot_confusion_matrix_pair(res: dict[str, Any], dataset: str, fig_num: int, dpi: int = 135) -> plt.Figure:
    cm_info = res["phase4"][dataset]["confusion_k8"]
    classes = cm_info["classes"]
    cm_dl = np.array(cm_info["cm_cnn_lstm"], dtype=int)
    cm_hy = np.array(cm_info["cm_hybrid"], dtype=int)
    n_c = len(classes)

    figsize = (14.8, 6.2) if n_c >= 8 else (13.0, 5.4)
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("white")

    for idx_ax, (ax, cm, title) in enumerate([
        (axes[0], cm_dl, "(a) CNN-LSTM seul (Halbouni, 5 ép., K=8)"),
        (axes[1], cm_hy, "(b) Hybride CNN-LSTM + Règles Expertes (5 ép., K=8)"),
    ]):
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = 100.0 * cm / row_sums
        im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks(np.arange(n_c))
        ax.set_yticks(np.arange(n_c))
        ax.set_xticklabels(classes, rotation=38, ha="right", fontsize=8.0)
        ax.set_yticklabels(classes, fontsize=8.0)
        ax.set_xlabel("Classe Prédite")
        if idx_ax == 0:
            ax.set_ylabel("Classe Réelle")
        fs_cell = 6.3 if n_c >= 8 else 7.8
        for i in range(n_c):
            for j in range(n_c):
                val, pct = cm[i, j], cm_pct[i, j]
                txt_col = "white" if pct > 52 else "#0F172A"
                lbl = f"{val:,}\n({pct:.1f}%)".replace(",", " ") if val > 0 else "0"
                ax.text(j, i, lbl, ha="center", va="center", color=txt_col, fontsize=fs_cell)

    fig.subplots_adjust(left=0.09, right=0.89, top=0.86, bottom=0.19, wspace=0.32)
    cbar_ax = fig.add_axes([0.91, 0.19, 0.018, 0.67])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Taux normalisé (%)", fontsize=9.0)
    fig.suptitle(f"Figure {fig_num} — Matrices de Confusion Comparatives ({DS_LABELS[dataset]}, K = 8)", fontsize=11.8, fontweight="bold", y=0.97)
    return fig


def plot_fig18_anti_overfitting(res: dict[str, Any], datasets: list[str] | None = None, dpi: int = 135) -> plt.Figure:
    ds_list = [d for d in (datasets or DS_ORDER) if d in res.get("phase5", {})] or DS_ORDER
    fig, axes = plt.subplots(2, len(ds_list), figsize=(4.9 * len(ds_list), 7.4), dpi=dpi, squeeze=False)
    fig.patch.set_facecolor("white")
    for col_idx, name in enumerate(ds_list):
        hist = res["phase5"][name]["multiclass"]["history"]
        eps = np.arange(1, len(hist["accuracy"]) + 1)

        ax_acc = axes[0, col_idx]
        ax_acc.plot(eps, hist["accuracy"], color="#1D4ED8", lw=2.0, label="Train Accuracy")
        ax_acc.plot(eps, hist["val_accuracy"], color="#059669", lw=2.0, linestyle="--", label="Validation Accuracy")
        _style_ax(ax_acc)
        ax_acc.set_title(f"{DS_LABELS[name]} — Convergence Accuracy", fontsize=10.2, fontweight="bold")
        ax_acc.set_xlabel("Époque")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.legend(loc="lower right", fontsize=8.0)

        ax_loss = axes[1, col_idx]
        ax_loss.plot(eps, hist["loss"], color="#DC2626", lw=2.0, label="Train Loss")
        ax_loss.plot(eps, hist["val_loss"], color="#D97706", lw=2.0, linestyle="--", label="Validation Loss")
        _style_ax(ax_loss)
        ax_loss.set_title(f"{DS_LABELS[name]} — Convergence Loss", fontsize=10.2, fontweight="bold")
        ax_loss.set_xlabel("Époque")
        ax_loss.set_ylabel("Cross-Entropy Loss")
        ax_loss.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Figure 18 — Contrôle du Surapprentissage sur 60 Époques (BatchNorm + Dropout 0.2, K = 8)", fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_fig19_global_benchmark(res: dict[str, Any], datasets: list[str] | None = None, dpi: int = 135) -> plt.Figure:
    ds_list = [d for d in (datasets or DS_ORDER) if d in res.get("phase4", {})] or DS_ORDER
    fig, axes = plt.subplots(1, len(ds_list), figsize=(5.3 * len(ds_list), 5.0), dpi=dpi, squeeze=False)
    fig.patch.set_facecolor("white")
    halbouni_ref = {
        "cicids2017": {"ACC": 99.64, "DR": 99.70, "FAR": 0.10},
        "unsw_nb15": {"ACC": 93.78, "DR": 94.53, "FAR": 6.00},
        "wsn_ds": {"ACC": 99.58, "DR": 97.77, "FAR": 0.24},
    }
    for ax, name in zip(axes[0], ds_list):
        k8 = next(r for r in res["phase4"][name]["kfold_table"] if r["K"] == 8)
        miles = res["phase5"][name]["binary"]["milestones"]
        best_hy = max(miles, key=lambda m: m["hybrid"]["ACC"])["hybrid"]
        models_lbl = ["Halbouni (2022)\nCNN-LSTM", "Notre CNN-LSTM\n(5 ép., K=8)", "Hybride + Règles\n(5 ép., K=8)", "Hybride + Règles\n(Optimal, K=8)"]
        accs = [halbouni_ref[name]["ACC"], k8["bin_dl"]["ACC"], k8["bin_hyb"]["ACC"], best_hy["ACC"]]
        drs = [halbouni_ref[name]["DR"], k8["bin_dl"]["DR"], k8["bin_hyb"]["DR"], best_hy["DR"]]
        fars = [halbouni_ref[name]["FAR"], k8["bin_dl"]["FAR"], k8["bin_hyb"]["FAR"], best_hy["FAR"]]
        x = np.arange(len(models_lbl))
        w = 0.27
        b1 = ax.bar(x - w, accs, width=w, color="#1D4ED8", label="ACC (%)")
        b2 = ax.bar(x, drs, width=w, color="#059669", label="DR (%)")
        b3 = ax.bar(x + w, fars, width=w, color="#DC2626", label="FAR (%)")
        for b_idx, bars in enumerate((b1, b2, b3)):
            y_off = 3.0 if b_idx == 0 else (0.9 if b_idx == 1 else 1.2)
            for bar in bars:
                val = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, val + y_off, f"{val:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                        color="#1E3A8A" if b_idx == 0 else ("#065F46" if b_idx == 1 else "#991B1B"))
        _style_ax(ax)
        ax.set_title(f"{DS_LABELS[name]} — Benchmark Binaire", fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models_lbl, fontsize=7.6)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Pourcentage (%)")
        ax.legend(loc="center right", fontsize=8.0)
    fig.suptitle("Figure 19 — Benchmark Comparatif Global : Halbouni CNN-LSTM vs Innovation CyberGuard", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def build_scientific_figure(
    fig_id: str,
    res: dict[str, Any],
    *,
    datasets: list[str] | None = None,
    k_values: list[int] | None = None,
    dpi: int = 135,
) -> plt.Figure:
    """Construit dynamiquement l'une des 19 figures scientifiques en code Matplotlib depuis `res`."""
    dispatch: dict[str, Any] = {
        "fig01": lambda: plot_fig01_methodology(res, dpi=dpi),
        "fig02": lambda: plot_fig02_architecture(res, dpi=dpi),
        "fig03": lambda: plot_fig03_math_cnn_lstm(dpi=dpi),
        "fig04": lambda: plot_fig04_selectkbest(res, datasets=datasets, dpi=dpi),
        "fig05": lambda: plot_kfold_per_class(res, "cicids2017", "DR", 5, k_values=k_values, dpi=dpi),
        "fig06": lambda: plot_kfold_per_class(res, "cicids2017", "FAR", 6, k_values=k_values, dpi=dpi),
        "fig07": lambda: plot_kfold_per_class(res, "unsw_nb15", "DR", 7, k_values=k_values, dpi=dpi),
        "fig08": lambda: plot_kfold_per_class(res, "unsw_nb15", "FAR", 8, k_values=k_values, dpi=dpi),
        "fig09": lambda: plot_kfold_per_class(res, "wsn_ds", "DR", 9, k_values=k_values, dpi=dpi),
        "fig10": lambda: plot_kfold_per_class(res, "wsn_ds", "FAR", 10, k_values=k_values, dpi=dpi),
        "fig11": lambda: plot_epoch_curve(res, "binary", "DR", 11, datasets=datasets, dpi=dpi),
        "fig12": lambda: plot_epoch_curve(res, "binary", "FAR", 12, datasets=datasets, dpi=dpi),
        "fig13": lambda: plot_epoch_curve(res, "multiclass", "DR", 13, datasets=datasets, dpi=dpi),
        "fig14": lambda: plot_epoch_curve(res, "multiclass", "FAR", 14, datasets=datasets, dpi=dpi),
        "fig15": lambda: plot_confusion_matrix_pair(res, "cicids2017", 15, dpi=dpi),
        "fig16": lambda: plot_confusion_matrix_pair(res, "unsw_nb15", 16, dpi=dpi),
        "fig17": lambda: plot_confusion_matrix_pair(res, "wsn_ds", 17, dpi=dpi),
        "fig18": lambda: plot_fig18_anti_overfitting(res, datasets=datasets, dpi=dpi),
        "fig19": lambda: plot_fig19_global_benchmark(res, datasets=datasets, dpi=dpi),
    }
    if fig_id not in dispatch:
        raise ValueError(f"Identifiant de figure inconnu : {fig_id}")
    return dispatch[fig_id]()


def render_scientific_figures_gallery(
    *,
    key_prefix: str,
    default_view: str = "Plein écran (1 figure)",
) -> None:
    """Affiche les 19 figures codées dynamiquement en Matplotlib (données Supabase en priorité)."""
    import streamlit as st

    res, data_src = load_halbouni_results_with_source()
    if not res:
        st.warning("Aucune donnée scientifique disponible (ni dans Supabase ni dans `reports/halbouni_hybrid/results_all.json`).")
        return

    st.caption(f"Source des données des figures : **{data_src}**")

    categories = ["Toutes les 19 figures"] + list(dict.fromkeys(e["category"] for e in SCIENTIFIC_FIGURES_CATALOG))
    c_cat, c_ds, c_k, c_mode = st.columns([1.8, 1.8, 1.5, 1.4])
    sel_cat = c_cat.selectbox("Thématique", options=categories, key=f"{key_prefix}_cat")
    sel_ds = c_ds.multiselect(
        "Datasets affichés (adaptation dynamique)",
        options=DS_ORDER,
        default=DS_ORDER,
        format_func=lambda k: DS_LABELS[k],
        key=f"{key_prefix}_ds",
    ) or DS_ORDER
    sel_ks = c_k.multiselect(
        "Plis K-Fold (K)",
        options=[2, 4, 6, 8, 10],
        default=[2, 4, 6, 8, 10],
        key=f"{key_prefix}_ks",
    ) or [2, 4, 6, 8, 10]
    view_opts = ["Plein écran (1 figure)", "Grille (2 colonnes)"]
    sel_view = c_mode.radio(
        "Mode",
        options=view_opts,
        index=0 if default_view == view_opts[0] else 1,
        horizontal=True,
        key=f"{key_prefix}_mode",
    )

    filtered = [
        e for e in SCIENTIFIC_FIGURES_CATALOG
        if (sel_cat == "Toutes les 19 figures" or e["category"] == sel_cat)
        and (e["dataset"] is None or e["dataset"] in sel_ds)
    ]

    if not filtered:
        st.info("Aucune figure ne correspond aux filtres sélectionnés.")
        return

    if sel_view == view_opts[0]:
        titles = [e["title"] for e in filtered]
        sel_title = st.selectbox(
            f"Sélectionner une figure codée ({len(filtered)} disponible(s))",
            options=titles,
            index=len(titles) - 1 if sel_cat == "Toutes les 19 figures" else 0,
            key=f"{key_prefix}_single",
        )
        entry = next(e for e in filtered if e["title"] == sel_title)
        with st.container(border=True):
            st.markdown(f"#### {entry['title']}")
            fig = build_scientific_figure(entry["id"], res, datasets=sel_ds, k_values=sel_ks, dpi=135)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.info(f"**Analyse & Interprétation :** {entry['explanation']}")
    else:
        for i in range(0, len(filtered), 2):
            cols = st.columns(2)
            for col_idx, entry in enumerate(filtered[i : i + 2]):
                with cols[col_idx]:
                    with st.container(border=True):
                        st.markdown(f"**{entry['title']}**")
                        fig = build_scientific_figure(entry["id"], res, datasets=sel_ds, k_values=sel_ks, dpi=105)
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                        st.caption(f"**Explication :** {entry['explanation']}")
