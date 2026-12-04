"""Composants UI réutilisables pour le tableau de bord CyberGuard."""

from __future__ import annotations

import streamlit as st

from cyberguard.alerts import AlertManager, mask_recipient
from cyberguard.dashboard.resources import get_ui_snapshot, invalidate_ui_cache


SEVERITY_BADGES: dict[str, str] = {
    "CRITICAL": "🔴 CRITICAL",
    "HIGH": "🟠 HIGH",
    "MEDIUM": "🟡 MEDIUM",
    "LOW": "🔵 LOW",
    "INFO": "⚪ INFO",
}


def format_severity_badge(severity: str) -> str:
    """Retourne un libellé visuel normalisé pour un niveau de gravité."""
    key = (severity or "INFO").upper()
    return SEVERITY_BADGES.get(key, key)


_RESPONSIVE_CSS = """
<style>
/* Conteneur principal fluide sur grands écrans et écrans compacts */
.main .block-container {
    max-width: 1580px;
    padding-top: clamp(2.5rem, 4vw, 3.25rem);
    padding-bottom: clamp(1.25rem, 3vw, 2.5rem);
    padding-left: clamp(0.75rem, 2.5vw, 2.25rem);
    padding-right: clamp(0.75rem, 2.5vw, 2.25rem);
}

/* Titres et métriques fluides */
h1 { font-size: clamp(1.35rem, 2.4vw, 2.1rem) !important; }
h2 { font-size: clamp(1.15rem, 1.9vw, 1.6rem) !important; }
h3 { font-size: clamp(1.02rem, 1.5vw, 1.3rem) !important; }

[data-testid="stMetricValue"] {
    font-size: clamp(1.1rem, 2vw, 1.75rem) !important;
    line-height: 1.2 !important;
}
[data-testid="stMetricLabel"] p {
    white-space: normal !important;
    line-height: 1.25 !important;
}

/* Onglets défilants horizontalement sans débordement */
[data-baseweb="tab-list"] {
    overflow-x: auto !important;
    flex-wrap: nowrap !important;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: thin;
    gap: 0.25rem;
}
[data-baseweb="tab"] {
    flex-shrink: 0 !important;
    white-space: nowrap !important;
}

/* Graphiques Matplotlib & tableaux adaptatifs */
[data-testid="stImage"],
[data-testid="stImage"] img,
[data-testid="stPyplotGlobalUseWarning"],
.stPlotlyChart {
    max-width: 100% !important;
    height: auto !important;
}
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    max-width: 100% !important;
    overflow-x: auto !important;
}

/* Tablettes (<= 1024px) : grille 2 colonnes fluide */
@media (max-width: 1024px) {
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.65rem !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: calc(50% - 0.5rem) !important;
        flex: 1 1 calc(50% - 0.5rem) !important;
    }
}

/* Smartphones (<= 640px) : pile verticale 1 colonne et boutons tactiles */
@media (max-width: 640px) {
    .main .block-container {
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"],
    button {
        min-height: 2.6rem !important;
    }
}

/* Garde le bouton d'ouverture du menu latéral visible en haut à gauche tout en masquant les boutons de droite */
header.stAppHeader,
[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: transparent !important;
    border-bottom: none !important;
    pointer-events: none !important;
}

[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    pointer-events: auto !important;
    visibility: visible !important;
    display: inline-flex !important;
}

[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"] button,
[data-testid="collapsedControl"] button {
    background: rgba(38, 39, 48, 0.92) !important;
    border: 1px solid rgba(250, 250, 250, 0.24) !important;
    border-radius: 8px !important;
    color: #fafafa !important;
    min-width: 2.35rem !important;
    min-height: 2.35rem !important;
}

[data-testid="stToolbarActions"],
[data-testid="stHeaderActionElements"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stStatusWidget"],
[data-testid="stDecoration"],
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
}
</style>
"""


def inject_responsive_css() -> None:
    """Injecte des règles CSS statiques pour adapter l'interface à tout type d'écran."""
    st.markdown(_RESPONSIVE_CSS, unsafe_allow_html=True)


def render_email_recipients_card(
    alert_manager: AlertManager,
    *,
    key_prefix: str,
    include_test_button: bool = False,
) -> None:
    """Panneau interactif permettant à toute personne autorisée de recevoir les alertes par e-mail."""
    with st.container(border=True):
        st.markdown("#### Destinataires des alertes E-mail")
        st.caption(
            "Saisissez une ou plusieurs adresses e-mail pour recevoir automatiquement les alertes de sécurité CyberGuard."
        )

        recipients = get_ui_snapshot(alert_manager)["recipients"]
        if recipients:
            st.markdown(f"**Destinataires actifs ({len(recipients)}) :**")
            for idx, addr in enumerate(recipients):
                col_addr, col_btn = st.columns([4, 1])
                col_addr.markdown(f"- `{mask_recipient(addr)}`")
                if col_btn.button("Retirer", key=f"{key_prefix}_rm_{idx}", use_container_width=True):
                    alert_manager.remove_email_recipient(addr)
                    invalidate_ui_cache()
                    st.success(f"Destinataire retiré ({mask_recipient(addr)}).")
                    st.rerun()
        else:
            st.warning("Aucun destinataire e-mail actif. Ajoutez une adresse ci-dessous.")

        col_in, col_add, col_reset = st.columns([3, 1.3, 1.3])
        with col_in:
            new_email = st.text_input(
                "Ajouter une adresse e-mail",
                placeholder="collegue@exemple.com",
                key=f"{key_prefix}_new_email",
                label_visibility="collapsed",
            )
        with col_add:
            if st.button("Ajouter ce destinataire", key=f"{key_prefix}_add_btn", type="primary", use_container_width=True):
                try:
                    updated = alert_manager.add_email_recipient(new_email)
                    invalidate_ui_cache()
                    st.success(f"Adresse ajoutée ({mask_recipient(new_email.strip())}). Total : {len(updated)}.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        with col_reset:
            if st.button("Restaurer par défaut", key=f"{key_prefix}_reset_btn", use_container_width=True):
                restored = alert_manager.reset_email_recipients_to_env()
                invalidate_ui_cache()
                st.info(f"Liste restaurée ({len(restored)} destinataire(s)).")
                st.rerun()

        if include_test_button:
            st.divider()
            col_target, col_send = st.columns([3, 1.5])
            with col_target:
                one_off = st.text_input(
                    "Tester une adresse précise (optionnel — vide = tous les destinataires actifs)",
                    placeholder="Laisser vide pour tester tous les destinataires actifs",
                    key=f"{key_prefix}_test_target",
                )
            with col_send:
                st.write("")
                if st.button("Envoyer un e-mail de test", key=f"{key_prefix}_quick_test", use_container_width=True):
                    try:
                        target_arg = one_off.strip() or None
                        results = alert_manager.send_test_email(recipient=target_arg)
                        for r in results:
                            if r.status == "SENT":
                                st.success(f"E-mail test envoyé ({r.recipient_masked}).")
                            elif r.status == "NOT_CONFIGURED":
                                st.warning("Service d'envoi e-mail non configuré par l'administrateur.")
                            else:
                                st.error(f"Échec de l'envoi ({r.recipient_masked}).")
                    except ValueError as exc:
                        st.error(str(exc))
