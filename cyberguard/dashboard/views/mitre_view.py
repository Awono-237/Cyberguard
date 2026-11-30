"""Page E — Référentiel MITRE ATT&CK et justification des mappings."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from cyberguard.alerts import AlertManager
from cyberguard.dashboard.resources import get_ui_snapshot
from cyberguard.mitre import MITRE_CATALOG


def render_mitre_view(alert_manager: AlertManager) -> None:
    st.header("Référentiel MITRE ATT&CK")
    st.caption(
        "Attribution stricte : aucune technique n'est associée sans justification technique suffisante."
    )

    alerts = get_ui_snapshot(alert_manager)["alerts"]
    mapped_df = pd.DataFrame()
    unmapped_df = pd.DataFrame()

    if alerts:
        df = pd.DataFrame(alerts)
        mapped_df = df[df["mitre_technique_id"].notna()].copy()
        unmapped_df = df[df["mitre_technique_id"].isna()].copy()

        with st.container(border=True):
            m1, m2, m3 = st.columns(3)
            m1.metric("Détections justifiées (MITRE)", len(mapped_df))
            m2.metric("Événements non attribués", len(unmapped_df))
            m3.metric(
                "Techniques distinctes observées",
                int(mapped_df["mitre_technique_id"].nunique()) if not mapped_df.empty else 0,
            )

    tab_mapped, tab_unmapped, tab_catalog = st.tabs([
        f"🎯 Techniques justifiées ({len(mapped_df)})",
        f"⚠️ Événements non attribués ({len(unmapped_df)})",
        f"📚 Catalogue MITRE intégré ({len(MITRE_CATALOG)})",
    ])

    with tab_mapped:
        if not alerts:
            st.info("Aucune détection enregistrée. Lancez d'abord une analyse réseau, web ou une simulation.")
        elif mapped_df.empty:
            st.caption("Aucune alerte avec technique MITRE ATT&CK justifiée pour le moment.")
        else:
            st.subheader("Synthèse par technique")
            summary = (
                mapped_df.groupby(["mitre_tactic_id", "mitre_tactic_name", "mitre_technique_id", "mitre_technique_name"])
                .agg(alertes=("alert_id", "count"), occurrences=("occurrence_count", "sum"))
                .reset_index()
                .sort_values("occurrences", ascending=False)
            )
            st.dataframe(summary, use_container_width=True, hide_index=True)

            st.subheader("Détail des preuves par alerte")
            detail_cols = [
                "alert_id", "origin", "attack_type", "mitre_tactic_name",
                "mitre_technique_id", "mitre_technique_name", "mitre_justification",
            ]
            st.dataframe(mapped_df[detail_cols], use_container_width=True, hide_index=True)

    with tab_unmapped:
        if not unmapped_df.empty:
            st.warning(
                "Les événements ci-dessous n'ont reçu aucune technique MITRE ATT&CK afin d'éviter toute attribution abusive."
            )
            st.dataframe(
                unmapped_df[["alert_id", "origin", "attack_type", "confidence", "mitre_justification"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("Aucun événement non attribué.")

    with tab_catalog:
        st.dataframe(pd.DataFrame(MITRE_CATALOG.values()), use_container_width=True, hide_index=True)
