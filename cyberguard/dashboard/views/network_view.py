"""Page B — Surveillance réseau (CSV / Zeek conn.log -> Détecteur + CNN-LSTM)."""

from __future__ import annotations

import os
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from cyberguard.alerts import AlertManager
from cyberguard.dashboard.charts import plot_live_hybrid_explainability
from cyberguard.dashboard.resources import (
    get_pipeline_bundle,
    get_ui_snapshot,
    invalidate_ui_cache,
    list_available_models,
    validate_uploaded_bytes,
)
from cyberguard.network import NetworkMonitor


def render_network_view(alert_manager: AlertManager) -> None:
    st.header("Surveillance réseau")
    st.caption(
        "Analyse hybride des flux réseau (CSV CICIDS2017 / UNSW-NB15 ou journal Zeek `conn.log` TSV / JSON)."
    )

    models_avail = list_available_models()
    n_recips = len(get_ui_snapshot(alert_manager)["recipients"])

    with st.container(border=True):
        st.markdown("#### Étape 1 — Configuration & Import du trafic")
        col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
        with col_cfg1:
            selected_model = st.selectbox(
                "Modèle hybride CNN-LSTM",
                options=["(Aucun — détecteur comportemental seul)"] + models_avail,
                index=1 if "cicids" in models_avail else 0,
            )
        with col_cfg2:
            origin_choice = st.selectbox(
                "Origine enregistrée",
                options=["surveillance_reseau", "dataset", "simulation"],
                index=0,
            )
        with col_cfg3:
            notify_enabled = st.checkbox(
                "Activer les notifications",
                value=False,
                help=f"Destinataires e-mail actuellement configurés : {n_recips}",
            )

        bundle = None
        if selected_model != "(Aucun — détecteur comportemental seul)":
            bundle, err = get_pipeline_bundle(os.path.join("models", selected_model))
            if err:
                st.warning(err)

        col_up, col_fmt = st.columns([3, 1.5])
        with col_up:
            uploaded = st.file_uploader(
                "Importer un fichier réseau (.csv, .parquet ou Zeek .log / .jsonl)",
                type=["csv", "parquet", "log", "txt", "jsonl"],
            )
        with col_fmt:
            fmt_hint = st.radio(
                "Format du fichier",
                options=["auto", "csv", "zeek"],
                horizontal=True,
            )

    if uploaded is None:
        with st.container(border=True):
            st.markdown("**Formats pris en charge**")
            st.caption(
                "- **CSV / Parquet CICIDS2017 / UNSW-NB15** : évaluation par le modèle hybride CNN-LSTM + Règles expertes + détecteur comportemental.\n"
                "- **Zeek `conn.log` (TSV / JSONL)** : analyse comportementale dédiée (PortScan, Brute Force, DoS, anomalies lentes)."
            )
        return

    if st.button("Lancer l'analyse réseau", type="primary"):
        raw_bytes = uploaded.getvalue()
        is_pq = uploaded.name.lower().endswith(".parquet")
        if not is_pq:
            ok_file, err_file = validate_uploaded_bytes(raw_bytes, uploaded.name)
            if not ok_file:
                st.error(err_file)
                return
        suffix = os.path.splitext(uploaded.name)[1] or ".csv"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        try:
            monitor = NetworkMonitor(bundle=bundle, alert_manager=alert_manager)
            with st.spinner("Analyse des flux réseau en cours..."):
                source_arg = pd.read_parquet(tmp_path) if is_pq else tmp_path
                res = monitor.analyze(
                    source_arg,
                    origin=origin_choice,
                    fmt=fmt_hint,
                    notify=notify_enabled,
                )

            engine_label = (
                "CNN-LSTM + Règles expertes + Comportemental"
                if res["cnn_lstm_executed"]
                else "Détecteur comportemental réseau"
            )
            alert_manager.record_analysis_run(
                origin=origin_choice,
                source_name=uploaded.name,
                events_count=res["n_flows"],
                detections_count=res["total_detections"],
                engine_used=engine_label,
            )
            invalidate_ui_cache()

            st.markdown("#### Étape 2 — Résultats de l'analyse")
            with st.container(border=True):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Flux collectés", res["n_flows"])
                m2.metric("Détections comportementales", len(res["behavioral_detections"]))
                m3.metric("Détections CNN-LSTM + Règles", len(res["ai_detections"]))
                m4.metric("Alertes transmises", len(res["alerts_dispatched"]))

            if res["cnn_lstm_executed"]:
                st.success(
                    f"Moteur hybride CNN-LSTM + Règles expertes exécuté ({res['ai_raw']['n_windows']} fenêtres)."
                )
            else:
                st.info(f"Compatibilité CNN-LSTM : {res['cnn_lstm_status']}")

            if res["total_detections"] == 0 and not res["cnn_lstm_executed"]:
                st.success("Aucune activité réseau suspecte ou malveillante détectée.")
            else:
                if res["total_detections"] == 0:
                    st.success("Aucune activité réseau suspecte ou malveillante détectée.")
                tab_beh, tab_ai, tab_soc = st.tabs([
                    f"Détections comportementales ({len(res['behavioral_detections'])})",
                    f"Détections CNN-LSTM + Règles ({len(res['ai_detections'])})",
                    "🧠 Explicabilité Hybride S.O.C",
                ])
                with tab_beh:
                    if res["behavioral_detections"]:
                        st.dataframe(pd.DataFrame(res["behavioral_detections"]), use_container_width=True, hide_index=True)
                    else:
                        st.caption("Aucune détection comportementale sur cet import.")
                with tab_ai:
                    if res["ai_detections"]:
                        st.dataframe(pd.DataFrame(res["ai_detections"]), use_container_width=True, hide_index=True)
                    else:
                        st.caption("Aucune détection IA réseau sur cet import.")
                with tab_soc:
                    ai_raw = res.get("ai_raw")
                    if ai_raw and "predictions_df" in ai_raw:
                        preds_df = ai_raw["predictions_df"]
                        lat = ai_raw.get("latency_ms_per_window", {})
                        s1, s2, s3, s4 = st.columns(4)
                        s1.metric("Fenêtres analysées", len(preds_df))
                        s2.metric("Alertes confirmées", int((preds_df["statut"] == "alerte").sum()))
                        s3.metric("Suspects non confirmés", int((preds_df["statut"] == "suspect_non_confirme").sum()))
                        s4.metric(
                            "Latence / fenêtre",
                            f"{float(lat.get('cnn_lstm', 0.0)) + float(lat.get('rules', 0.0)):.3f} ms",
                        )
                        fig_exp = plot_live_hybrid_explainability(preds_df, selected_model.upper())
                        st.pyplot(fig_exp, use_container_width=True)
                        plt.close(fig_exp)
                        st.dataframe(preds_df.head(200), use_container_width=True, hide_index=True)
                    else:
                        st.info("Sélectionnez un modèle CNN-LSTM compatible pour afficher l'explicabilité fenêtre par fenêtre.")
        except Exception as exc:
            st.error(f"Erreur lors de l'analyse réseau : {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
