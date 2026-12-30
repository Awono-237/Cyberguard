"""Page A - Tableau de bord général CyberGuard."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from cyberguard.alerts import AlertManager
from cyberguard.dashboard.charts import (
    plot_attack_categories_barh,
    plot_confidence_distribution,
    plot_incidents_timeline,
    plot_mitre_techniques_barh,
    plot_origin_bar,
    plot_runs_activity,
    plot_severity_bar,
    plot_top_sources_barh,
)
from cyberguard.dashboard.components import format_severity_badge
from cyberguard.dashboard.figures_catalog import (
    SCIENTIFIC_FIGURES_CATALOG,
    build_scientific_figure,
    load_halbouni_results_with_source,
    render_scientific_figures_gallery,
    sync_scientific_results_to_supabase,
)
from cyberguard.dashboard.resources import get_ui_snapshot, invalidate_ui_cache


def render_overview(alert_manager: AlertManager) -> None:
    st.header("Tableau de bord - Supervision CyberGuard")
    res_hal, res_src = load_halbouni_results_with_source()
    st.caption(
        f"Base opérationnelle : **{alert_manager.storage_status}** · "
        f"Données scientifiques (19 figures) : **{res_src}**"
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

    tab_viz, tab_figs, tab_recent, tab_runs = st.tabs([
        "Synthèse visuelle",
        "Figures Scientifiques (19 · 3 Datasets)",
        f"Dernières alertes ({min(len(alerts), 15)})",
        f"Journal des analyses ({len(runs)})",
    ])

    with tab_viz:
        col_left, col_right = st.columns(2)
        with col_left:
            with st.container(border=True):
                if by_sev:
                    fig = plot_severity_bar(by_sev)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.subheader("Alertes par niveau de gravité")
                    st.caption("Aucune alerte.")

        with col_right:
            with st.container(border=True):
                if by_orig:
                    fig = plot_origin_bar(by_orig)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.subheader("Répartition des détections par origine")
                    st.caption("Aucune détection.")

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            with st.container(border=True):
                by_type = stats.get("by_attack_type", {})
                if by_type:
                    fig = plot_attack_categories_barh(by_type)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.subheader("Statistiques par catégorie d'attaque")
                    st.caption("Aucune catégorie.")

        with col_c2:
            with st.container(border=True):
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
                        fig = plot_incidents_timeline(ts_df)
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    else:
                        st.subheader("Évolution temporelle des incidents")
                        st.caption("Horodatages indisponibles.")
                else:
                    st.subheader("Évolution temporelle des incidents")
                    st.caption("Aucun incident.")

        col_n1, col_n2 = st.columns(2)
        with col_n1:
            with st.container(border=True):
                fig = plot_mitre_techniques_barh(alerts)
                if fig is not None:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.subheader("Techniques MITRE ATT&CK détectées")
                    st.caption("Aucune technique MITRE associée.")

        with col_n2:
            with st.container(border=True):
                fig = plot_top_sources_barh(alerts)
                if fig is not None:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.subheader("Top sources / IP attaquantes")
                    st.caption("Aucune source enregistrée.")

        col_n3, col_n4 = st.columns(2)
        with col_n3:
            with st.container(border=True):
                fig = plot_confidence_distribution(alerts)
                if fig is not None:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.subheader("Distribution de la confiance")
                    st.caption("Aucune mesure de confiance.")

        with col_n4:
            with st.container(border=True):
                fig = plot_runs_activity(runs)
                if fig is not None:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.subheader("Détections par session d'analyse")
                    st.caption("Aucune session enregistrée.")

        st.divider()
        hdr_l, hdr_r = st.columns([3.5, 1.3])
        hdr_l.subheader("Figures Scientifiques Codées en Direct — Méthode Hybride (3 Datasets)")
        if alert_manager.storage_backend == "supabase" and hdr_r.button(
            "Synchroniser vers Supabase", key="ov_sync_sb_btn", use_container_width=True
        ):
            ok_sync, msg_sync = sync_scientific_results_to_supabase()
            if ok_sync:
                invalidate_ui_cache()
                st.success(msg_sync)
                st.rerun()
            else:
                st.error(msg_sync)
        st.caption(
            f"Source active : **{res_src}** — graphiques générés dynamiquement par Matplotlib (zéro image statique). "
            "Consultez l'onglet « Figures Scientifiques (19 · 3 Datasets) » pour filtrer par dataset / K-Fold et explorer les 19 figures."
        )
        if res_hal:
            highlight_ids = ["fig19", "fig18", "fig17", "fig15"]
            entry_map = {e["id"]: e for e in SCIENTIFIC_FIGURES_CATALOG}
            highlights = [entry_map[fid] for fid in highlight_ids if fid in entry_map]
            for i in range(0, len(highlights), 2):
                hcols = st.columns(2)
                for idx_c, entry in enumerate(highlights[i : i + 2]):
                    with hcols[idx_c]:
                        with st.container(border=True):
                            st.markdown(f"**{entry['title']}**")
                            fig_live = build_scientific_figure(entry["id"], res_hal, dpi=125)
                            st.pyplot(fig_live, use_container_width=True)
                            plt.close(fig_live)
                            st.caption(f"**Explication :** {entry['explanation']}")

    with tab_figs:
        st.subheader("Galerie Interactive des 19 Figures Codées en Direct (Matplotlib · Supabase)")
        st.caption("Chaque figure est tracée dynamiquement depuis Supabase (`halbouni_hybrid_results_v1`) avec repli local automatique et s'adapte aux filtres ci-dessous.")
        render_scientific_figures_gallery(key_prefix="overview_figs", default_view="Plein écran (1 figure)")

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
