"""Page A - Tableau de bord général CyberGuard (supervision opérationnelle temps réel)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from cyberguard.alerts import AlertManager
from cyberguard.dashboard.components import format_severity_badge
from cyberguard.dashboard.interactive_charts import (
    alt_attack_categories,
    alt_confidence_dist,
    alt_incidents_timeline,
    alt_mitre_techniques,
    alt_origin_bar,
    alt_runs_activity,
    alt_severity_bar,
    alt_top_sources,
)
from cyberguard.dashboard.resources import get_ui_snapshot


def _show_chart(chart, empty_title: str, empty_msg: str) -> None:
    if chart is not None:
        st.altair_chart(chart, width="stretch", theme="streamlit")
    else:
        st.subheader(empty_title)
        st.caption(empty_msg)


def render_overview(alert_manager: AlertManager) -> None:
    st.header("Tableau de bord — Supervision CyberGuard")
    st.caption(
        "Vue consolidée en temps réel des événements analysés, des alertes détectées "
        "et de la cartographie MITRE ATT&CK."
    )

    snap = get_ui_snapshot(alert_manager)
    stats = snap["stats"]
    alerts = snap["alerts"]
    runs = snap["runs"]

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
        c5.metric("Laboratoire / Fichiers", f"{n_sim} / {n_ds}")

    if not alerts and not runs:
        st.info(
            "Aucune analyse enregistrée pour le moment. Lancez une analyse réseau/web ou une simulation "
            "depuis Paramètres & Laboratoire pour alimenter les indicateurs temps réel."
        )
        return

    tab_viz, tab_recent, tab_runs = st.tabs([
        "Supervision temps réel",
        f"Dernières alertes ({min(len(alerts), 15)})",
        f"Journal des analyses ({len(runs)})",
    ])

    with tab_viz:
        col_1, col_2 = st.columns(2)
        with col_1:
            with st.container(border=True):
                _show_chart(alt_severity_bar(by_sev), "Alertes par niveau de gravité", "Aucune alerte.")
        with col_2:
            with st.container(border=True):
                _show_chart(alt_origin_bar(by_orig), "Répartition par canal", "Aucune détection.")

        col_3, col_4 = st.columns(2)
        with col_3:
            with st.container(border=True):
                _show_chart(
                    alt_attack_categories(stats.get("by_attack_type", {})),
                    "Distribution par catégorie de menace",
                    "Aucune catégorie.",
                )
        with col_4:
            with st.container(border=True):
                _show_chart(
                    alt_incidents_timeline(alerts),
                    "Évolution temporelle des incidents",
                    "Horodatages indisponibles.",
                )

        col_5, col_6 = st.columns(2)
        with col_5:
            with st.container(border=True):
                _show_chart(
                    alt_mitre_techniques(alerts),
                    "Techniques MITRE ATT&CK observées",
                    "Aucune technique MITRE associée.",
                )
        with col_6:
            with st.container(border=True):
                _show_chart(
                    alt_top_sources(alerts),
                    "Principales sources et adresses IP",
                    "Aucune source enregistrée.",
                )

        col_7, col_8 = st.columns(2)
        with col_7:
            with st.container(border=True):
                _show_chart(
                    alt_confidence_dist(alerts),
                    "Indice de confiance des détections",
                    "Aucune mesure de confiance.",
                )
        with col_8:
            with st.container(border=True):
                _show_chart(
                    alt_runs_activity(runs),
                    "Activité des sessions d'analyse",
                    "Aucune session enregistrée.",
                )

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
            st.dataframe(df_recent[cols], width="stretch", hide_index=True)
        else:
            st.caption("Aucune alerte récente.")

    with tab_runs:
        if runs:
            st.dataframe(pd.DataFrame(runs[:25]), width="stretch", hide_index=True)
        else:
            st.caption("Aucune session d'analyse enregistrée.")
