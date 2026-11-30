"""Page D — Gestion des alertes SQLite et historique des notifications."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from cyberguard.alerts import SEVERITY_ORDER, VALID_ORIGINS, AlertManager
from cyberguard.dashboard.components import format_severity_badge, render_email_recipients_card
from cyberguard.dashboard.resources import get_cached_notifications, get_ui_snapshot, invalidate_ui_cache


def render_alerts_view(alert_manager: AlertManager) -> None:
    st.header("Gestion des alertes et notifications")

    snap = get_ui_snapshot(alert_manager)
    alerts = snap["alerts"]
    notifications = get_cached_notifications(alert_manager, limit=500)

    filtered = pd.DataFrame()
    if alerts:
        df = pd.DataFrame(alerts)
        df["dt"] = pd.to_datetime(df["timestamp"], errors="coerce")

        with st.container(border=True):
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total alertes", len(df))
            s2.metric("Nouvelles / En cours", int(df["status"].isin(["nouvelle", "en_cours"]).sum()))
            s3.metric("Confirmées", int((df["status"] == "confirmee").sum()))
            s4.metric("Notifications envoyées", sum(1 for n in notifications if n.get("status") == "SENT"))

    tab_alerts, tab_treat, tab_notifs = st.tabs([
        f"📋 File des alertes ({len(alerts)})",
        "🔍 Traitement & Preuves",
        f"📬 Destinataires & Historique ({len(notifications)})",
    ])

    with tab_alerts:
        if not alerts:
            st.info("Aucune alerte enregistrée dans SQLite pour le moment.")
        else:
            with st.container(border=True):
                f1, f2, f3, f4 = st.columns(4)
                with f1:
                    sev_opts = [s for s in sorted(SEVERITY_ORDER, key=lambda x: -SEVERITY_ORDER[x]) if s in set(df["severity"])]
                    sel_sev = st.multiselect("Gravité", options=sev_opts, default=sev_opts)
                with f2:
                    orig_opts = [o for o in VALID_ORIGINS if o in set(df["origin"])]
                    sel_orig = st.multiselect("Origine", options=orig_opts, default=orig_opts)
                with f3:
                    cat_opts = sorted(df["attack_type"].dropna().unique().tolist())
                    sel_cat = st.multiselect("Catégorie", options=cat_opts, default=cat_opts)
                with f4:
                    valid_dates = df["dt"].dropna()
                    if not valid_dates.empty:
                        min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
                        date_range = st.date_input("Période (UTC)", value=(min_d, max_d))
                    else:
                        date_range = None

            mask = (
                df["severity"].isin(sel_sev)
                & df["origin"].isin(sel_orig)
                & df["attack_type"].isin(sel_cat)
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                d_start, d_end = date_range
                mask &= (df["dt"].dt.date >= d_start) & (df["dt"].dt.date <= d_end)

            filtered = df[mask].copy()
            st.subheader(f"Alertes filtrées ({len(filtered)})")
            display_df = filtered.copy()
            if "severity" in display_df.columns:
                display_df["severity"] = display_df["severity"].map(format_severity_badge)
            display_cols = [
                c for c in (
                    "alert_id", "timestamp", "last_seen", "origin", "severity",
                    "attack_type", "confidence", "src_ip", "dst_port", "endpoint",
                    "mitre_technique_id", "occurrence_count", "status",
                ) if c in display_df.columns
            ]
            st.dataframe(display_df[display_cols], use_container_width=True, hide_index=True)

    with tab_treat:
        if filtered.empty:
            st.info("Aucune alerte disponible selon les filtres actuels.")
        else:
            id_list = filtered["alert_id"].tolist()
            sel_id = st.selectbox("Sélectionner une alerte à traiter", options=id_list)
            row = filtered[filtered["alert_id"] == sel_id].iloc[0].to_dict()

            c_left, c_right = st.columns([2, 1])
            with c_left:
                with st.container(border=True):
                    st.markdown(
                        f"**Type :** `{row['attack_type']}` | **Gravité :** {format_severity_badge(row['severity'])} | **Origine :** `{row['origin']}`"
                    )
                    st.markdown(f"**Description :** {row['description']}")
                    st.markdown(
                        f"**MITRE ATT&CK :** `{row.get('mitre_technique_id') or 'Non attribué'}` "
                        f"({row.get('mitre_tactic_name') or '-'}) — {row.get('mitre_justification') or ''}"
                    )
                    st.json(row.get("evidence", {}))

            with c_right:
                with st.container(border=True):
                    status_options = ["nouvelle", "en_cours", "confirmee", "faux_positif", "resolue"]
                    cur_idx = status_options.index(row["status"]) if row["status"] in status_options else 0
                    new_status = st.selectbox("Statut de traitement", options=status_options, index=cur_idx)
                    if st.button("Mettre à jour le statut", type="primary", use_container_width=True):
                        if alert_manager.update_alert_status(sel_id, new_status):
                            invalidate_ui_cache()
                            st.success(f"Statut de l'alerte {sel_id} mis à jour : {new_status}")
                            st.rerun()

            alert_notifs = [n for n in notifications if n["alert_id"] == sel_id]
            st.markdown("**Notifications associées à cette alerte :**")
            if alert_notifs:
                st.dataframe(pd.DataFrame(alert_notifs), use_container_width=True, hide_index=True)
            else:
                st.caption("Aucune notification enregistrée pour cette alerte.")

    with tab_notifs:
        render_email_recipients_card(alert_manager, key_prefix="alerts_recips", include_test_button=True)
        st.subheader("Historique des notifications envoyées")
        if notifications:
            notif_df = pd.DataFrame(notifications)
            all_statuses = ["SENT", "FAILED", "NOT_CONFIGURED", "SKIPPED_DEDUP", "SKIPPED_QUOTA"]
            present_st = sorted(set(notif_df["status"].tolist()) | set(all_statuses))
            sel_st = st.multiselect("Filtrer par statut de notification", options=present_st, default=present_st)
            st.dataframe(
                notif_df[notif_df["status"].isin(sel_st)],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("Aucune tentative de notification enregistrée.")
