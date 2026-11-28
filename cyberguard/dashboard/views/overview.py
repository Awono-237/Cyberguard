"""Page A — Tableau de bord général CyberGuard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from cyberguard.alerts import AlertManager
from cyberguard.dashboard.components import format_severity_badge


def render_overview(alert_manager: AlertManager) -> None:
    st.header("Tableau de bord — Supervision CyberGuard")
    st.caption("Vue consolidée des flux analysés, détections actives et notifications enregistrées dans SQLite.")

    stats = alert_manager.get_stats()
    alerts = alert_manager.list_alerts(limit=500)
    runs = alert_manager.list_analysis_runs(limit=100)

    by_sev = stats.get("by_severity", {})
    by_orig = stats.get("by_origin", {})
    n_net = int(by_orig.get("surveillance_reseau", 0))
    n_web = int(by_orig.get("surveillance_web", 0))
    n_sim = int(by_orig.get("simulation", 0))
    n_ds = int(by_orig.get("dataset", 0))

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Événements analysés", f"{stats['total_events_analyzed']:,}")
        c2.metric("Alertes enregistrées", f"{stats['total_alerts']:,}")
        c3.metric("Critiques / Élevées", f"{by_sev.get('CRITICAL', 0)} / {by_sev.get('HIGH', 0)}")
        c4.metric("Réseau / Web", f"{n_net} / {n_web}")
        c5.metric("Simulation / Dataset", f"{n_sim} / {n_ds}")

    if not alerts and not runs:
        st.info(
            "Aucune analyse enregistrée pour le moment. Commencez par configurer vos destinataires ou lancer une analyse :"
        )
        g1, g2, g3 = st.columns(3)
        with g1:
            with st.container(border=True):
                st.markdown("**1. Notifications E-mail**")
                st.caption("Ajoutez un ou plusieurs destinataires dans **Paramètres & Laboratoire** → *Notifications & Destinataires*.")
        with g2:
            with st.container(border=True):
                st.markdown("**2. Surveillance Réseau / Web**")
                st.caption("Importez un CSV CICIDS2017/UNSW, un journal Zeek `conn.log` ou des logs HTTP Apache/Nginx.")
        with g3:
            with st.container(border=True):
                st.markdown("**3. Laboratoire isolé**")
                st.caption("Exécutez les scénarios d'attaque contrôlés pour vérifier la détection et les alertes en temps réel.")
        return

    tab_viz, tab_recent, tab_runs = st.tabs(
        ["📊 Synthèse visuelle", f"🚨 Dernières alertes ({min(len(alerts), 15)})", f"🧾 Journal des analyses ({len(runs)})"]
    )

    with tab_viz:
        col_left, col_right = st.columns(2)
        with col_left:
            with st.container(border=True):
                st.subheader("Alertes par niveau de gravité")
                if by_sev:
                    sev_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
                    sev_df = pd.DataFrame({
                        "Gravité": [s for s in sev_order if s in by_sev],
                        "Nombre": [by_sev[s] for s in sev_order if s in by_sev],
                    }).set_index("Gravité")
                    st.bar_chart(sev_df)
                else:
                    st.caption("Aucune alerte.")

        with col_right:
            with st.container(border=True):
                st.subheader("Répartition des détections par origine")
                if by_orig:
                    orig_df = pd.DataFrame({
                        "Origine": list(by_orig.keys()),
                        "Nombre": list(by_orig.values()),
                    }).set_index("Origine")
                    st.bar_chart(orig_df)
                else:
                    st.caption("Aucune détection.")

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            with st.container(border=True):
                st.subheader("Statistiques par catégorie d'attaque")
                by_type = stats.get("by_attack_type", {})
                if by_type:
                    cat_df = pd.DataFrame({
                        "Catégorie": list(by_type.keys()),
                        "Alertes": list(by_type.values()),
                    }).sort_values("Alertes", ascending=False).set_index("Catégorie")
                    st.bar_chart(cat_df)
                else:
                    st.caption("Aucune catégorie.")

        with col_c2:
            with st.container(border=True):
                st.subheader("Évolution temporelle des incidents")
                if alerts:
                    df_al = pd.DataFrame(alerts)
                    df_al["horodatage"] = pd.to_datetime(df_al["timestamp"], errors="coerce")
                    df_al = df_al.dropna(subset=["horodatage"])
                    if not df_al.empty:
                        ts_df = (
                            df_al.assign(tranche=df_al["horodatage"].dt.floor("min"))
                            .groupby("tranche")["occurrence_count"]
                            .sum()
                            .rename("Occurrences")
                        )
                        st.line_chart(ts_df)
                    else:
                        st.caption("Horodatages indisponibles.")
                else:
                    st.caption("Aucun incident.")

    with tab_recent:
        if alerts:
            df_recent = pd.DataFrame(alerts[:15])
            if "severity" in df_recent.columns:
                df_recent["severity"] = df_recent["severity"].map(format_severity_badge)
            cols = [
                c for c in (
                    "timestamp", "origin", "severity", "attack_type", "confidence",
                    "src_ip", "mitre_technique_id", "occurrence_count", "status",
                ) if c in df_recent.columns
            ]
            st.dataframe(df_recent[cols], use_container_width=True, hide_index=True)
        else:
            st.caption("Aucune alerte récente.")

    with tab_runs:
        if runs:
            st.dataframe(pd.DataFrame(runs[:25]), use_container_width=True, hide_index=True)
        else:
            st.caption("Aucune session d'analyse enregistrée.")
