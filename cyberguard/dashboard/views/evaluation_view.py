"""Page F — Évaluation des performances (CNN-LSTM vs Règles vs Hybride)."""

from __future__ import annotations

import os
import tempfile

import pandas as pd
import streamlit as st

from cyberguard.dashboard.resources import (
    get_pipeline_bundle,
    list_available_models,
    load_evaluation_artifacts,
    validate_uploaded_bytes,
)
from cyberguard.evaluation import compare_approaches, compute_per_class_report
from cyberguard.pipeline import analyze_dataframe


def render_evaluation_view() -> None:
    st.header("Évaluation des performances")

    models_avail = list_available_models()
    if not models_avail:
        st.warning("Aucun modèle entraîné trouvé dans `models/`. Exécutez `python -m cyberguard.pipeline`.")
        return

    sel_model = st.selectbox("Jeu de modèle évalué", options=models_avail)
    model_dir = os.path.join("models", sel_model)
    art = load_evaluation_artifacts(model_dir)
    rep = art["report"]

    if rep:
        if rep.get("synthetic_mode", True):
            st.warning(
                "AVERTISSEMENT SCIENTIFIQUE : Les métriques ci-dessous ont été mesurées sur des **données synthétiques** (`--demo`). "
                "Elles valident le bon fonctionnement technique du pipeline mais ne doivent pas être présentées comme des performances "
                "validées sur les jeux de données réels CICIDS2017 ou UNSW-NB15."
            )
        else:
            st.success("Résultats mesurés sur données réelles indépendantes.")

    tab_summary, tab_classes, tab_live = st.tabs([
        "📈 Synthèse & Comparaison",
        "🧬 Détail par classe",
        "🧪 Évaluer un CSV réel",
    ])

    with tab_summary:
        if rep:
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Backend", rep.get("backend", "N/A"))
                c2.metric("Fenêtre W", rep.get("window", "N/A"))
                c3.metric("Variables sélectionnées", rep.get("n_features_selected", "N/A"))
                c4.metric("Couverture règles (test)", f"{rep.get('rules_coverage_test_pct', 0):.2f} %")

            hyb = rep.get("comparison", {}).get("Hybride (CNN-LSTM + Règles)")
            if hyb:
                st.subheader("Indicateurs du système hybride")
                with st.container(border=True):
                    m1, m2, m3, m4, m5, m6 = st.columns(6)
                    m1.metric("Accuracy", f"{hyb['Accuracy']:.2f} %")
                    m2.metric("Precision", f"{hyb['Precision']:.2f} %")
                    m3.metric("Recall", f"{hyb['Recall']:.2f} %")
                    m4.metric("F1-score", f"{hyb['F1']:.2f} %")
                    m5.metric("FAR", f"{hyb['FAR']:.2f} %")
                    m6.metric("FNR", f"{hyb['FNR']:.2f} %")

        if art["comparison_df"] is not None:
            st.subheader("Comparaison : CNN-LSTM seul vs Règles expertes vs Hybride")
            st.dataframe(art["comparison_df"].round(3), use_container_width=True)

    with tab_classes:
        if art["per_class_df"] is not None:
            st.subheader("Performances détaillées par classe (Hybride)")
            st.dataframe(art["per_class_df"].round(2), use_container_width=True)
        else:
            st.caption("Aucun rapport par classe disponible pour ce modèle.")

    with tab_live:
        st.subheader("Évaluer sur un fichier CSV labellisé indépendant (données réelles)")
        eval_csv = st.file_uploader("Importer un CSV labellisé (colonne 'Label' ou 'label')", type=["csv"], key="eval_csv")
        if eval_csv is not None and st.button("Évaluer le fichier importé", type="primary"):
            raw_bytes = eval_csv.getvalue()
            ok_file, err_file = validate_uploaded_bytes(raw_bytes, eval_csv.name)
            if not ok_file:
                st.error(err_file)
                return
            bundle, err = get_pipeline_bundle(model_dir)
            if err or bundle is None:
                st.error(err or "Modèle indisponible.")
                return
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            try:
                df_in = pd.read_csv(tmp_path, low_memory=False)
                df_in.columns = [c.strip() for c in df_in.columns]
                if "Label" in df_in.columns and "label" not in df_in.columns:
                    df_in = df_in.rename(columns={"Label": "label"})
                res = analyze_dataframe(df_in, bundle)
                if res["y_true"] is None:
                    st.error("Impossible d'évaluer : la colonne 'label' est absente ou contient des classes inconnues.")
                else:
                    cmp_live = compare_approaches(
                        res["y_true"], res["P_dl"], res["P_rules"], res["cov"], res["wgt"],
                        bundle.fusion, bundle.artifacts.benign_idx, virt=res["virt"],
                    )
                    pc_live = compute_per_class_report(res["y_true"], res["y_pred"], bundle.artifacts.classes)
                    st.success(f"Évaluation terminée sur {res['n_windows']} fenêtres.")
                    st.dataframe(cmp_live.round(3), use_container_width=True)
                    st.dataframe(pc_live.round(2), use_container_width=True)
            except Exception as exc:
                st.error(f"Erreur d'évaluation : {exc}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
