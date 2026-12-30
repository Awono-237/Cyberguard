"""Point d'entrée Streamlit de la plateforme CyberGuard."""

from __future__ import annotations

import streamlit as st

from cyberguard.dashboard.components import inject_responsive_css


def main() -> None:
    st.set_page_config(
        page_title="CyberGuard - Détection Hybride d'Intrusions",
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_responsive_css()

    from config.settings import CyberGuardSettings
    from cyberguard.dashboard.resources import (
        get_alert_manager,
        get_ui_snapshot,
        invalidate_ui_cache,
        list_available_models,
    )
    from cyberguard.dashboard.views import (
        render_alerts_view,
        render_evaluation_view,
        render_mitre_view,
        render_network_view,
        render_overview,
        render_settings_view,
        render_web_view,
    )

    alert_manager = get_alert_manager()

    st.sidebar.title("CyberGuard")
    st.sidebar.caption("IDS Hybride CNN-LSTM + Règles expertes")

    pages = {
        "Tableau de bord": lambda: render_overview(alert_manager),
        "Surveillance réseau": lambda: render_network_view(alert_manager),
        "Surveillance web": lambda: render_web_view(alert_manager),
        "Gestion des alertes": lambda: render_alerts_view(alert_manager),
        "Référentiel MITRE ATT&CK": lambda: render_mitre_view(alert_manager),
        "Évaluation des performances": render_evaluation_view,
        "Paramètres & Laboratoire": lambda: render_settings_view(alert_manager),
    }

    choice = st.sidebar.radio("Navigation", options=list(pages.keys()))

    st.sidebar.divider()
    models_avail = list_available_models()
    snap = get_ui_snapshot(alert_manager)
    stats = snap["stats"]
    by_sev = stats.get("by_severity", {})
    crit_high = int(by_sev.get("CRITICAL", 0)) + int(by_sev.get("HIGH", 0))
    email_recips = snap["recipients"]
    smtp_host = CyberGuardSettings.from_env().smtp.host

    with st.sidebar.container(border=True):
        st.markdown("**État du système**")
        db_badge = "Synchronisée" if alert_manager.storage_backend == "supabase" else "Locale"
        st.caption(f"Base de données : `{db_badge}`")
        st.caption(f"Moteurs IA : `{', '.join(models_avail) if models_avail else 'aucun'}`")
        st.caption("Couverture : `CIC-IDS2017 · UNSW-NB15 · WSN-DS`")
        st.caption(f"Alertes enregistrées : `{stats['total_alerts']}` (Crit/High : `{crit_high}`)")
        st.caption(
            f"Notifications E-mail : `{len(email_recips)}` destinataire(s) "
            f"({'Prêt' if smtp_host and email_recips else 'à configurer'})"
        )
        if st.button("Actualiser les données", key="sidebar_refresh_btn", use_container_width=True):
            invalidate_ui_cache()
            st.rerun()

    st.sidebar.caption(
        "Parcours recommandé : 1) Destinataires (Paramètres) → 2) Analyse ou Laboratoire → 3) Alertes & MITRE."
    )

    pages[choice]()


if __name__ == "__main__":
    main()
