"""Catalogue des 19 figures scientifiques haute résolution (300 DPI)
et de leurs explications chiffrées pour l'interface CyberGuard (Streamlit)."""

from __future__ import annotations

import os
from typing import TypedDict


class FigureEntry(TypedDict):
    file: str
    title: str
    category: str
    explanation: str


FIGURES_DIR = os.path.join("reports", "halbouni_hybrid", "figures")

SCIENTIFIC_FIGURES_CATALOG: list[FigureEntry] = [
    {
        "file": "fig01_methodologie_hybride.png",
        "title": "Figure 1 — Organigramme méthodologique hybride (CNN-LSTM + Règles Expertes)",
        "category": "Architecture & Formules",
        "explanation": (
            "Synthétise la chaîne complète sans fuite de données : nettoyage strict (CIC-IDS2017, UNSW-NB15, WSN-DS), "
            "prétraitement ajusté sur Train (StandardScaler, SelectKBest, Stratified K-Fold), traitement parallèle par "
            "le réseau CNN-LSTM 3 blocs et le moteur de règles expertes bicouche, puis Fusion Adaptative Neuro-Symbolique α(x)."
        ),
    },
    {
        "file": "fig02_architecture_cnn_lstm_regles.png",
        "title": "Figure 2 — Architecture détaillée 3 blocs CNN-LSTM (16→32→64) + Règles",
        "category": "Architecture & Formules",
        "explanation": (
            "Détaille les 3 blocs empilés Conv1D(ReLU) → MaxPooling1D(2) → BatchNormalization(0,9) → LSTM → Dropout(0,2) "
            "en parallèle avec la branche symbolique (règles métier LEACH/TCP/TTL + clauses SI...ET...ALORS haute précision) "
            "et la porte de fusion α(x) = σ(βᵀg(x)) optimisée par L-BFGS-B sur validation."
        ),
    },
    {
        "file": "fig03_convolution_et_lstm.png",
        "title": "Figure 3 — Formules mathématiques CNN, BatchNorm, LSTM et Fusion Neuro-Symbolique",
        "category": "Architecture & Formules",
        "explanation": (
            "Illustre visuellement les Équations 1 à 11 : extraction spatiale Conv1D + ReLU, stabilisation BatchNorm, "
            "cellule LSTM à 4 portes (oubli, entrée, candidat, sortie) et pondération par confiance entropique u(P)."
        ),
    },
    {
        "file": "fig04_nettoyage_et_selectkbest.png",
        "title": "Figure 4 — Impact du nettoyage strict et sélection SelectKBest (3 datasets)",
        "category": "Architecture & Formules",
        "explanation": (
            "Compare ACC et FAR selon le nombre de variables retenues : les courbes hybrides (traits pleins) surpassent "
            "systématiquement le CNN-LSTM seul (pointillés). Optima retenus : 50 variables (CIC-IDS2017), 42 (UNSW-NB15) et 18 (WSN-DS)."
        ),
    },
    {
        "file": "fig05_kfold_dr_cicids2017.png",
        "title": "Figure 5 — Stratified K-Fold (K=2..10) : Detection Rate par classe (CIC-IDS2017)",
        "category": "Stratified K-Fold",
        "explanation": (
            "À droite (Hybride + Règles), les 6 classes de CIC-IDS2017 se stabilisent durablement entre 95 % et 100 %, "
            "éliminant les creux de rappel observés sur SSH-Patator (90,4 % → 98,3 %) et Web Attack (93,2 % → 94,9 %) en DL seul."
        ),
    },
    {
        "file": "fig06_kfold_far_cicids2017.png",
        "title": "Figure 6 — Stratified K-Fold (K=2..10) : False Alarm Rate par classe (CIC-IDS2017)",
        "category": "Stratified K-Fold",
        "explanation": (
            "Les pics de faux positifs sur Normal (> 1,3 %) et Web Attack (~0,40 %) visibles en CNN-LSTM seul "
            "s'effondrent dans le panneau hybride (FAR global multiclasse divisé par 2,5 : 0,35 % → 0,14 % à K=8)."
        ),
    },
    {
        "file": "fig07_kfold_dr_unsw_nb15.png",
        "title": "Figure 7 — Stratified K-Fold (K=2..10) : Detection Rate par classe (UNSW-NB15)",
        "category": "Stratified K-Fold",
        "explanation": (
            "Sur UNSW-NB15 strictement dédoublonné (162 745 flux uniques), la fusion neuro-symbolique réactive "
            "les attaques ultra-minoritaires : Worms (0 % → 20,6 %), Analysis (1,0 % → 9,3 %), Backdoor (6,9 % → 13,8 %) et Shellcode (50,9 % → 59,1 %)."
        ),
    },
    {
        "file": "fig08_kfold_far_unsw_nb15.png",
        "title": "Figure 8 — Stratified K-Fold (K=2..10) : False Alarm Rate par classe (UNSW-NB15)",
        "category": "Stratified K-Fold",
        "explanation": (
            "Le modèle hybride lisse les oscillations de faux positifs sur Normal, Exploits et DoS à travers tous les plis K "
            "et réduit le FAR multiclasse sur chaque valeur de K (jusqu'à 2,75 % à K=10)."
        ),
    },
    {
        "file": "fig09_kfold_dr_wsn_ds.png",
        "title": "Figure 9 — Stratified K-Fold (K=2..10) : Detection Rate par classe (WSN-DS)",
        "category": "Stratified K-Fold",
        "explanation": (
            "Percée majeure sur les capteurs LEACH : la courbe Blackhole, bloquée entre 38 % et 72 % en CNN-LSTM seul, "
            "bondit immédiatement autour de 99,4 % (+61,1 pts à K=8) grâce à la règle physique R_WSN_1."
        ),
    },
    {
        "file": "fig10_kfold_far_wsn_ds.png",
        "title": "Figure 10 — Stratified K-Fold (K=2..10) : False Alarm Rate par classe (WSN-DS)",
        "category": "Stratified K-Fold",
        "explanation": (
            "Le pic de fausses alertes sur Grayhole (1,80 % à 2,5 % en DL seul) s'effondre à 0,10 % dans le modèle hybride, "
            "abaissant le FAR multiclasse global de 0,76 % à 0,41 % à K=8."
        ),
    },
    {
        "file": "fig11_epochs_dr_binary.png",
        "title": "Figure 11 — Effet du nombre d'époques (5→60) sur le DR Binaire",
        "category": "Époques & Anti-Surapprentissage",
        "explanation": (
            "Les courbes hybrides démarrent nettement plus haut dès l'époque 5 et atteignent 99,60 % (CIC-IDS2017), "
            "98,74 % (WSN-DS) et 89,52 % (UNSW-NB15), dominant le CNN-LSTM seul sur toute la plage."
        ),
    },
    {
        "file": "fig12_epochs_far_binary.png",
        "title": "Figure 12 — Effet du nombre d'époques (5→60) sur le FAR Binaire",
        "category": "Époques & Anti-Surapprentissage",
        "explanation": (
            "Sur CIC-IDS2017, l'hybride verrouille le FAR à 0,20 %–0,21 % dès l'époque 5 (vs 1,83 % en DL seul) ; "
            "sur WSN-DS il converge vers 0,14 %–0,15 % sans dérive sur 60 époques."
        ),
    },
    {
        "file": "fig13_epochs_dr_multiclass.png",
        "title": "Figure 13 — Effet du nombre d'époques (5→60) sur le DR Multiclasse",
        "category": "Époques & Anti-Surapprentissage",
        "explanation": (
            "En multiclasse, les règles expertes accélèrent fortement la convergence : WSN-DS atteint 99,40 %–99,47 % dès l'époque 5 "
            "(niveau jamais atteint par le CNN-LSTM seul même en 60 époques) et CIC-IDS2017 culmine à 99,53 %."
        ),
    },
    {
        "file": "fig14_epochs_far_multiclass.png",
        "title": "Figure 14 — Effet du nombre d'époques (5→60) sur le FAR Multiclasse",
        "category": "Époques & Anti-Surapprentissage",
        "explanation": (
            "Le FAR multiclasse hybride décroît régulièrement et se stabilise à 0,17 %–0,18 % (CIC-IDS2017), "
            "0,44 % (WSN-DS) et 2,79 % (UNSW-NB15), systématiquement inférieur ou égal au DL seul."
        ),
    },
    {
        "file": "fig15_confusion_matrix_cicids2017.png",
        "title": "Figure 15 — Matrices de confusion comparatives CIC-IDS2017 (K=8)",
        "category": "Matrices de Confusion",
        "explanation": (
            "Les 149 faux positifs Normal → Web Attack du CNN-LSTM seul tombent à 0 avec le système hybride, "
            "tandis que la diagonale progresse sur toutes les classes (SSH-Patator 90,4 % → 98,3 %, Web Attack 93,2 % → 94,9 %)."
        ),
    },
    {
        "file": "fig16_confusion_matrix_unsw_nb15.png",
        "title": "Figure 16 — Matrices de confusion comparatives UNSW-NB15 (K=8)",
        "category": "Matrices de Confusion",
        "explanation": (
            "Les matrices 10×10 montrent la réactivation nette des diagonales sur les attaques rares "
            "(Worms 0 % → 20,6 %, Analysis 1 % → 9,3 %, Backdoor 6,9 % → 13,8 %, Shellcode 50,9 % → 59,1 %) avec moins d'erreurs sur Normal."
        ),
    },
    {
        "file": "fig17_confusion_matrix_wsn_ds.png",
        "title": "Figure 17 — Matrices de confusion comparatives WSN-DS (K=8)",
        "category": "Matrices de Confusion",
        "explanation": (
            "Élimine quasi totalement la confusion hors diagonale entre Blackhole et Grayhole : "
            "Blackhole bondit de 38,3 % à 99,4 % et l'Accuracy multiclasse atteint 99,56 % (FAR 0,41 %)."
        ),
    },
    {
        "file": "fig18_anti_overfitting_courbes.png",
        "title": "Figure 18 — Preuve anti-surapprentissage sur 60 époques (Train vs Validation)",
        "category": "Époques & Anti-Surapprentissage",
        "explanation": (
            "Les 6 panneaux (Accuracy & Loss Train vs Validation) prouvent l'absence totale de surapprentissage : "
            "à l'époque 60, l'écart |Train - Val| vaut 0,00 % (CIC-IDS2017), 0,26 % (WSN-DS) et 1,23 % (UNSW-NB15), sans remontée de perte."
        ),
    },
    {
        "file": "fig19_benchmark_global_innovation.png",
        "title": "Figure 19 — Benchmark comparatif global : Halbouni CNN-LSTM vs Innovation CyberGuard",
        "category": "Benchmark Global",
        "explanation": (
            "Synthèse finale ACC / DR / FAR sur les 3 datasets : CyberGuard Hybride bat le CNN-LSTM seul sur tous les benchmarks "
            "et dépasse la référence Halbouni (2022) sur CIC-IDS2017 (99,72 %–99,74 %) et WSN-DS (99,74 %, FAR 0,14 %)."
        ),
    },
]


def render_scientific_figures_gallery(
    *,
    key_prefix: str,
    default_view: str = "Grille (2 colonnes)",
) -> None:
    """Affiche la galerie interactive des 19 figures scientifiques (300 DPI) avec leurs explications."""
    import streamlit as st

    available = [
        entry for entry in SCIENTIFIC_FIGURES_CATALOG
        if os.path.exists(os.path.join(FIGURES_DIR, entry["file"]))
    ]
    if not available:
        st.warning("Aucune figure trouvée dans `reports/halbouni_hybrid/figures/`.")
        return

    categories = ["Toutes les 19 figures"] + list(dict.fromkeys(e["category"] for e in available))
    c_cat, c_mode = st.columns([2.2, 1.3])
    sel_cat = c_cat.selectbox(
        "Filtrer par thématique scientifique",
        options=categories,
        key=f"{key_prefix}_cat",
    )
    view_opts = ["Grille (2 colonnes)", "Vue détaillée (1 figure plein écran)"]
    sel_view = c_mode.radio(
        "Affichage",
        options=view_opts,
        index=0 if default_view == view_opts[0] else 1,
        horizontal=True,
        key=f"{key_prefix}_mode",
    )

    filtered = (
        available
        if sel_cat == "Toutes les 19 figures"
        else [e for e in available if e["category"] == sel_cat]
    )

    if sel_view == view_opts[1]:
        titles = [e["title"] for e in filtered]
        sel_title = st.selectbox(
            f"Sélectionner une figure ({len(filtered)} disponible(s))",
            options=titles,
            index=len(titles) - 1 if sel_cat == "Toutes les 19 figures" else 0,
            key=f"{key_prefix}_single",
        )
        entry = next(e for e in filtered if e["title"] == sel_title)
        with st.container(border=True):
            st.markdown(f"#### {entry['title']}")
            st.image(os.path.join(FIGURES_DIR, entry["file"]), use_container_width=True)
            st.info(f"**Analyse & Interprétation :** {entry['explanation']}")
    else:
        for i in range(0, len(filtered), 2):
            cols = st.columns(2)
            for col_idx, entry in enumerate(filtered[i : i + 2]):
                with cols[col_idx]:
                    with st.container(border=True):
                        st.markdown(f"**{entry['title']}**")
                        st.image(os.path.join(FIGURES_DIR, entry["file"]), use_container_width=True)
                        st.caption(f"**Explication :** {entry['explanation']}")
