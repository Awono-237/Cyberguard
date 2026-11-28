"""Composants UI réutilisables pour le tableau de bord CyberGuard."""

from __future__ import annotations

import streamlit as st

from cyberguard.alerts import AlertManager, mask_recipient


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

        recipients = alert_manager.get_email_recipients()
        if recipients:
            st.markdown(f"**Destinataires actifs ({len(recipients)}) :**")
            for idx, addr in enumerate(recipients):
                col_addr, col_btn = st.columns([4, 1])
                col_addr.markdown(f"- `{mask_recipient(addr)}`")
                if col_btn.button("Retirer", key=f"{key_prefix}_rm_{idx}", use_container_width=True):
                    alert_manager.remove_email_recipient(addr)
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
                    st.success(f"Adresse ajoutée ({mask_recipient(new_email.strip())}). Total : {len(updated)}.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        with col_reset:
            if st.button("Restaurer par défaut", key=f"{key_prefix}_reset_btn", use_container_width=True):
                restored = alert_manager.reset_email_recipients_to_env()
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
