"""Tests Phase 4 : Interface Streamlit (AppTest), Laboratoire isolé et sécurité des secrets."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

from cyberguard.alerts import AlertManager, AlertStorage
from cyberguard.dashboard.resources import get_pipeline_bundle
from cyberguard.pipeline import load_pipeline
from lab.manage_lab import (
    COMPOSE_FILE,
    cleanup_lab_outputs,
    docker_lab_action,
    is_docker_available,
    run_isolated_simulation,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_streamlit_app_boots_and_navigates_all_pages_without_crash(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "ui_test.db")
        monkeypatch.setenv("CYBERGUARD_ALERTS_DB", db_path)
        monkeypatch.setenv("SMTP_PASSWORD", "SECRET_SMTP_DO_NOT_LEAK")
        monkeypatch.setenv("SMS_API_KEY", "SECRET_SMS_DO_NOT_LEAK")

        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception

        pages = [
            "Tableau de bord",
            "Surveillance réseau",
            "Surveillance web",
            "Gestion des alertes",
            "Référentiel MITRE ATT&CK",
            "Évaluation des performances",
            "Paramètres & Laboratoire",
        ]
        for page in pages:
            at.sidebar.radio[0].set_value(page).run()
            assert not at.exception, f"Erreur sur la page {page}: {at.exception}"

        # Test 10 : aucun secret ne doit apparaître dans les éléments affichés
        rendered_texts = " ".join(
            [str(el.value) for el in at.markdown]
            + [str(el.value) for el in at.text]
            + [str(el.value) for el in at.info]
            + [str(el.value) for el in at.warning]
            + [str(el.value) for el in at.success]
        )
        assert "SECRET_SMTP_DO_NOT_LEAK" not in rendered_texts
        assert "SECRET_SMS_DO_NOT_LEAK" not in rendered_texts


def test_config_error_resilience_missing_model() -> None:
    # Test 9 : un modèle manquant ou erroné retourne une erreur propre sans planter
    bundle, err = get_pipeline_bundle("models/modele_inexistant")
    assert bundle is None
    assert err is not None and "Impossible de charger" in err


def test_isolated_lab_simulation_feeds_sqlite_and_cleans_up(monkeypatch) -> None:
    # Vérifie que le docker-compose est bien isolé (internal: true, pas de host network)
    with open(COMPOSE_FILE, "r", encoding="utf-8") as f:
        compose_txt = f.read()
    assert "internal: true" in compose_txt
    assert "network_mode: host" not in compose_txt
    assert "privileged: true" not in compose_txt

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "lab_alerts.db")
        out_dir = os.path.join(tmp, "lab_out")
        monkeypatch.setenv("CYBERGUARD_ALERTS_DB", db_path)
        # Isole le test des identifiants réels présents dans .env
        for k in ("SMTP_HOST", "SMTP_FROM", "ALERT_EMAIL_TO", "SMS_API_URL", "ALERT_SMS_TO"):
            monkeypatch.setenv(k, "")

        mgr = AlertManager(storage=AlertStorage(db_path))
        bundle = load_pipeline("models/cicids") if os.path.exists("models/cicids/dataset_artifacts.json") else None

        res = run_isolated_simulation(
            mgr,
            bundle=bundle,
            scenarios=("network", "web"),
            output_dir=out_dir,
            notify=True,
            seed=42,
            prefer_docker=False,
        )
        assert res["network_analysis"]["n_flows"] > 0
        assert res["network_analysis"]["total_detections"] >= 3
        assert res["web_analysis"]["n_requests"] > 0
        assert res["web_analysis"]["total_detections"] >= 5

        # Vérifie que les alertes et statuts de notifications (NOT_CONFIGURED / SKIPPED_DEDUP) sont en SQLite
        alerts = mgr.list_alerts(limit=200)
        assert len(alerts) > 0
        assert all(a["origin"] == "simulation" for a in alerts)
        notifs = mgr.list_notifications(limit=200)
        assert len(notifs) > 0
        assert any(n["status"] in ("NOT_CONFIGURED", "SKIPPED_DEDUP", "SENT", "FAILED") for n in notifs)

        # Vérifie que Streamlit affiche bien les alertes et stats SQLite après simulation
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception
        at.sidebar.radio[0].set_value("Gestion des alertes").run()
        assert not at.exception
        assert len(at.dataframe) >= 1

        at.sidebar.radio[0].set_value("Référentiel MITRE ATT&CK").run()
        assert not at.exception

        # Test 8 : nettoyage des fichiers temporaires du laboratoire
        removed = cleanup_lab_outputs(out_dir)
        assert removed >= 2
        remaining = [f for f in os.listdir(out_dir) if f != ".gitkeep"]
        assert remaining == []


def test_docker_isolated_lab_end_to_end(monkeypatch) -> None:
    import pytest

    ok, msg = is_docker_available()
    if not ok:
        pytest.skip(f"Docker indisponible : {msg}")

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "docker_alerts.db")
        monkeypatch.setenv("CYBERGUARD_ALERTS_DB", db_path)
        mgr = AlertManager(storage=AlertStorage(db_path))
        bundle = load_pipeline("models/cicids") if os.path.exists("models/cicids/dataset_artifacts.json") else None

        res = run_isolated_simulation(
            mgr,
            bundle=bundle,
            scenarios=("network", "web"),
            notify=False,
            seed=42,
            prefer_docker=True,
        )
        assert res["mode"] == "docker_isolated"
        assert res["network_analysis"]["n_flows"] >= 18
        assert res["network_analysis"]["total_detections"] >= 3
        assert res["web_analysis"]["n_requests"] >= 14
        assert res["web_analysis"]["total_detections"] >= 5
        assert mgr.get_stats()["total_alerts"] > 0

        ok_ps, ps_out = docker_lab_action("ps")
        assert ok_ps
        assert "cyberguard_lab" not in ps_out
        assert cleanup_lab_outputs() >= 2


def test_settings_streamlit_secrets_fallback(monkeypatch) -> None:
    import streamlit as st
    import config.settings as settings_mod

    fake_secrets = {
        "SUPABASE_URL": "https://demo-cloud.supabase.co/",
        "supabase": {"key": "sb_publishable_demo_key"},
        "SMTP_HOST": "smtp.example.org",
    }
    monkeypatch.setattr(settings_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.setattr(st, "secrets", fake_secrets, raising=False)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    monkeypatch.setenv("SMTP_HOST", "smtp.env-override.org")

    cfg = settings_mod.CyberGuardSettings.from_env()
    assert cfg.supabase.url == "https://demo-cloud.supabase.co"
    assert cfg.supabase.key == "sb_publishable_demo_key"
    assert cfg.smtp.host == "smtp.env-override.org"

