"""Page C - Surveillance web (indépendante du CNN-LSTM réseau)."""

from __future__ import annotations

import os
import tempfile

import pandas as pd
import streamlit as st

from cyberguard.alerts import AlertManager
from cyberguard.dashboard.resources import get_ui_snapshot, invalidate_ui_cache, validate_uploaded_bytes
from cyberguard.web import WebMonitor


def render_web_view(alert_manager: AlertManager) -> None:
    st.header("Surveillance web (module HTTP indépendant)")
    st.info(
        "Séparation stricte réseau/web : ce module extrait des caractéristiques HTTP dédiées "
        "et n'applique pas le modèle CNN-LSTM réseau aux requêtes web."
    )

    n_recips = len(get_ui_snapshot(alert_manager)["recipients"])
    with st.container(border=True):
        st.markdown("#### Étape 1 - Configuration & Import des journaux HTTP")
        col1, col2 = st.columns(2)
        with col1:
            origin_choice = st.selectbox(
                "Origine enregistrée",
                options=["surveillance_web", "simulation"],
                index=0,
            )
        with col2:
            notify_enabled = st.checkbox(
                "Activer les notifications",
                value=False,
                key="web_notify",
                help=f"Destinataires e-mail actuellement configurés : {n_recips}",
            )

        uploaded = st.file_uploader(
            "Importer des journaux HTTP (Apache / Nginx / JSONL / CSV)",
            type=["log", "txt", "jsonl", "json", "csv"],
        )

    if uploaded is None:
        with st.container(border=True):
            st.markdown("**Menaces HTTP surveillées**")
            st.caption(
                "Injections SQL (SQLi), Cross-Site Scripting (XSS), Path Traversal, Command Injection "
                "et attaques par force brute sur points de terminaison d'authentification."
            )
        return

    if st.button("Lancer l'analyse HTTP", type="primary"):
        raw_bytes = uploaded.getvalue()
        ok_file, err_file = validate_uploaded_bytes(raw_bytes, uploaded.name)
        if not ok_file:
            st.error(err_file)
            return
        suffix = os.path.splitext(uploaded.name)[1] or ".log"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        try:
            monitor = WebMonitor(alert_manager=alert_manager)
            with st.spinner("Analyse des requêtes HTTP en cours..."):
                res = monitor.analyze(tmp_path, origin=origin_choice, notify=notify_enabled)

            alert_manager.record_analysis_run(
                origin=origin_choice,
                source_name=uploaded.name,
                events_count=res["n_requests"],
                detections_count=res["total_detections"],
                engine_used="Règles HTTP dédiées (WebMonitor)",
            )
            invalidate_ui_cache()

            st.markdown("#### Étape 2 - Résultats de l'analyse HTTP")
            with st.container(border=True):
                m1, m2, m3 = st.columns(3)
                m1.metric("Requêtes HTTP analysées", res["n_requests"])
                m2.metric("Détections (Règles HTTP)", res["total_detections"])
                m3.metric("Détections IA réseau", 0, help="Le CNN-LSTM réseau n'est pas appliqué au trafic HTTP.")

            tab_det, tab_feat = st.tabs([
                f"Détections web & preuves ({len(res['detections'])})",
                f"Caractéristiques HTTP extraites ({len(res['features_df'])})",
            ])
            with tab_det:
                if res["detections"]:
                    rows = []
                    for det in res["detections"]:
                        rows.append({
                            "Moteur": "Règles HTTP dédiées",
                            "Catégorie": det["attack_type"],
                            "Confiance": det["confidence"],
                            "IP Source": det.get("src_ip"),
                            "Endpoint": det.get("endpoint"),
                            "Règle": det.get("rule_id"),
                            "Preuves": str(det.get("evidence", {})),
                            "Description": det["description"],
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.success("Aucune attaque web (SQLi, XSS, Traversal, Brute Force HTTP) détectée.")

            with tab_feat:
                if not res["features_df"].empty:
                    st.dataframe(res["features_df"], use_container_width=True, hide_index=True)
                else:
                    st.caption("Aucune caractéristique HTTP extraite.")
        except Exception as exc:
            st.error(f"Erreur lors de l'analyse HTTP : {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
