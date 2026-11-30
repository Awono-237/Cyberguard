"""Page G — Paramètres (SMTP/SMS sécurisés, déduplication, état composants, laboratoire)."""

from __future__ import annotations

import os

import streamlit as st

from config.settings import CyberGuardSettings
from cyberguard.ai import HAS_TF
from cyberguard.alerts import (
    AlertManager,
    AlertRecord,
    SmsNotifier,
)
from cyberguard.alerts.models import utc_now_iso
from cyberguard.dashboard.components import render_email_recipients_card
from cyberguard.dashboard.resources import (
    get_cached_docker_status,
    get_pipeline_bundle,
    get_ui_snapshot,
    invalidate_ui_cache,
    list_available_models,
)
from lab.manage_lab import (
    cleanup_lab_outputs,
    docker_lab_action,
    run_isolated_simulation,
)


def render_settings_view(alert_manager: AlertManager) -> None:
    st.header("Paramètres, Notifications & Laboratoire isolé")
    settings = CyberGuardSettings.from_env()
    docker_ok, _docker_msg = get_cached_docker_status()
    models_avail = list_available_models()

    tab_notif, tab_lab, tab_sys = st.tabs([
        "✉️ Notifications & Destinataires",
        "🧪 Laboratoire isolé",
        "🖥️ État du service",
    ])

    with tab_notif:
        render_email_recipients_card(alert_manager, key_prefix="settings_recips", include_test_button=False)

        active_recips = get_ui_snapshot(alert_manager)["recipients"]
        email_ready = bool(settings.smtp.host and settings.smtp.sender and active_recips)

        with st.container(border=True):
            st.markdown("#### Test d'envoi des alertes")
            if email_ready:
                st.success(f"Service d'envoi e-mail prêt ({len(active_recips)} destinataire(s) actif(s)).")
            else:
                st.warning("Service d'envoi e-mail incomplet ou aucun destinataire défini.")

            test_target = st.text_input(
                "Tester une adresse précise (optionnel — laisser vide pour envoyer à tous les destinataires actifs)",
                placeholder="collegue@exemple.com",
                key="settings_test_email_target",
            )

            b_test_email, b_test_sms = st.columns(2)
            with b_test_email:
                if st.button("Envoyer un e-mail de test", type="primary", use_container_width=True):
                    try:
                        res_list = alert_manager.send_test_email(recipient=test_target.strip() or None)
                        for r in res_list:
                            if r.status == "SENT":
                                st.success(f"E-mail test envoyé ({r.recipient_masked}).")
                            elif r.status == "NOT_CONFIGURED":
                                st.warning("Service d'envoi e-mail non configuré.")
                            else:
                                st.error(f"Échec d'envoi ({r.recipient_masked}).")
                    except ValueError as exc:
                        st.error(str(exc))
            with b_test_sms:
                if st.button("Envoyer un SMS de test", use_container_width=True):
                    cur = CyberGuardSettings.from_env()
                    test_alert = AlertRecord(
                        origin="simulation",
                        attack_type="Test Notification SMS",
                        severity="INFO",
                        confidence=1.0,
                        description="SMS de test envoyé depuis Paramètres CyberGuard.",
                        src_ip="127.0.0.1",
                    )
                    res_list = SmsNotifier(cur.sms).send(test_alert)
                    for r in res_list:
                        alert_manager.storage.record_notification(
                            test_alert.alert_id, utc_now_iso(), r.channel, r.recipient_masked, r.status, r.detail
                        )
                        if r.status == "SENT":
                            st.success(f"SMS test envoyé ({r.recipient_masked}).")
                        elif r.status == "NOT_CONFIGURED":
                            st.info("Notifications SMS désactivées.")
                        else:
                            st.error(f"Échec d'envoi SMS ({r.recipient_masked}).")

        with st.container(border=True):
            st.subheader("Regroupement des alertes identiques")
            cur_dedup = int(alert_manager.dedup_window_seconds)
            c_ded1, c_ded2 = st.columns([3, 1.5])
            with c_ded1:
                new_dedup = st.number_input(
                    "Fenêtre de déduplication (secondes, 0–86400)",
                    min_value=0,
                    max_value=86400,
                    value=cur_dedup,
                    step=30,
                )
            with c_ded2:
                st.write("")
                if st.button("Enregistrer la fenêtre de déduplication", use_container_width=True):
                    try:
                        saved = alert_manager.set_dedup_window_seconds(int(new_dedup))
                        st.success(f"Fenêtre de déduplication enregistrée : {saved} s")
                    except Exception as exc:
                        st.error(f"Paramètre invalide : {exc}")

    with tab_lab:
        st.subheader("Laboratoire de simulation isolé (environnements autorisés uniquement)")
        if not docker_ok:
            st.info(
                "Le laboratoire exécute les scénarios de test en environnement local isolé "
                "et transmet les événements générés aux modules de détection."
            )
        else:
            st.success("Environnement de simulation isolé prêt.")

        with st.container(border=True):
            col_s1, col_s2, col_s3 = st.columns(3)
            with col_s1:
                sim_net = st.checkbox("Scénarios réseau (PortScan, Brute Force, DoS, lent)", value=True)
            with col_s2:
                sim_web = st.checkbox("Scénarios web (SQLi, XSS, Traversal, Brute Force HTTP)", value=True)
            with col_s3:
                sim_notify = st.checkbox(
                    "Envoyer notifications e-mail sur cette simulation",
                    value=False,
                    help="Si coché, les alertes détectées seront notifiées aux destinataires e-mail actifs.",
                )

            b_run, b_clean = st.columns(2)
            with b_run:
                if st.button("Exécuter les simulations isolées", type="primary", use_container_width=True):
                    selected = tuple(s for s, on in (("network", sim_net), ("web", sim_web)) if on)
                    if not selected:
                        st.warning("Sélectionnez au moins un scénario.")
                    else:
                        bundle = None
                        if "cicids" in models_avail:
                            bundle, _ = get_pipeline_bundle(os.path.join("models", "cicids"))
                        with st.spinner("Exécution des scénarios isolés en cours..."):
                            sim_res = run_isolated_simulation(
                                alert_manager,
                                bundle=bundle,
                                scenarios=selected,
                                notify=sim_notify,
                            )
                        invalidate_ui_cache()
                        st.success("Simulation terminée.")
                        r1, r2, r3 = st.columns(3)
                        if sim_res.get("network_analysis"):
                            na = sim_res["network_analysis"]
                            r1.metric("Réseau (Comportemental)", f"{na['total_detections']} détections", f"{na['n_flows']} flux")
                        if sim_res.get("ai_analysis"):
                            aa = sim_res["ai_analysis"]
                            r2.metric("Réseau (IA Hybride)", f"{aa['total_detections']} détections", f"{aa['n_flows']} flux")
                        if sim_res.get("web_analysis"):
                            wa = sim_res["web_analysis"]
                            r3.metric("Web (HTTP)", f"{wa['total_detections']} détections", f"{wa['n_requests']} req")

            with b_clean:
                if st.button("Arrêter & nettoyer le laboratoire", use_container_width=True):
                    removed = cleanup_lab_outputs()
                    msg = f"{removed} fichier(s) temporaire(s) nettoyé(s)."
                    if docker_ok:
                        ok_down, _down_out = docker_lab_action("down")
                        msg += " Conteneurs arrêtés." if ok_down else " Erreur lors de l'arrêt des conteneurs."
                    st.info(msg)

    with tab_sys:
        st.subheader("État général du service")
        db_state = getattr(alert_manager, "storage_status", "Opérationnel")
        if "repli" in db_state.lower() or "absentes" in db_state.lower():
            db_label = "Base locale active (tables distantes en attente de création)"
        elif getattr(alert_manager, "storage_backend", "") == "supabase":
            db_label = "Base distante connectée"
        else:
            db_label = "Opérationnel"
        comp_rows = [
            ("Moteur d'analyse IA", "Opérationnel" if HAS_TF else "Mode standard"),
            ("Modèles de détection", "Prêts" if models_avail else "Absents"),
            ("Stockage des alertes", db_label),
            ("Notifications e-mail", "Actives" if email_ready else "Incomplètes"),
            ("Laboratoire de simulation", "Disponible (isolé)" if docker_ok else "Mode local isolé"),
        ]
        st.table({"Service": [r[0] for r in comp_rows], "État": [r[1] for r in comp_rows]})
