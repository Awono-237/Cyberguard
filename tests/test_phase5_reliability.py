"""Tests Phase 5 : Audit faux positifs, résilience fichiers invalides, erreurs SMTP/SMS et scaler JSON."""

from __future__ import annotations

import os
import tempfile

import pytest

from config.settings import SmsConfig, SmtpConfig
from cyberguard.alerts import AlertManager, AlertStorage, EmailNotifier, SmsNotifier
from cyberguard.dashboard.resources import MAX_UPLOAD_BYTES, validate_uploaded_bytes
from cyberguard.datasets import DatasetArtifacts, generate_synthetic_dataset
from cyberguard.network import NetworkMonitor
from cyberguard.pipeline import load_pipeline
from cyberguard.web import WebMonitor


def test_network_behavioral_zero_fp_on_benign_sessions() -> None:
    bundle = load_pipeline("models/cicids") if os.path.exists("models/cicids/dataset_artifacts.json") else None
    df = generate_synthetic_dataset("cicids", n_total=320, seed=42)
    benign_srcs = set(df[df["label"] == "BENIGN"]["src_id"].unique())

    res = NetworkMonitor(bundle=bundle).analyze(df, origin="simulation", notify=False)
    fp_beh = [d for d in res["behavioral_detections"] if d["src_ip"] in benign_srcs]
    assert len(fp_beh) == 0, f"Faux positifs comportementaux restants : {fp_beh}"


def test_web_monitor_zero_fp_and_evasion_comment_sqli() -> None:
    wm = WebMonitor()
    benign_http = [
        {"src_ip": "10.0.0.1", "method": "GET", "path": "/"},
        {"src_ip": "10.0.0.1", "method": "GET", "path": "/search", "query": "q=python+and+security"},
        {"src_ip": "10.0.0.1", "method": "GET", "path": "/docs", "query": "section=or+1=1+explanation"},
        {"src_ip": "10.0.0.2", "method": "GET", "path": "/callback", "query": "token=" + "a" * 520},
        *[
            {"src_ip": "10.0.0.3", "method": "POST", "path": "/login", "status_code": 200}
            for _ in range(6)
        ],
    ]
    rb = wm.analyze(benign_http, notify=False)
    assert rb["total_detections"] == 0

    evasive = [
        {"src_ip": "10.0.0.9", "method": "GET", "path": "/search", "query": "q=1/**/UNION/**/SELECT/**/1,2"},
        {"src_ip": "10.0.0.9", "method": "GET", "path": "/img", "query": "x=<img src=x onerror=prompt(1)>"},
        {"src_ip": "10.0.0.9", "method": "GET", "path": "/dl", "query": "f=../../windows/win.ini"},
    ]
    ra = wm.analyze(evasive, notify=False)
    assert ra["total_detections"] == 3


def test_upload_validation_and_invalid_inputs() -> None:
    ok_empty, _ = validate_uploaded_bytes(b"", "empty.csv")
    assert ok_empty is False
    ok_bin, _ = validate_uploaded_bytes(b"\x00\x01\x02PNG", "evil.bin")
    assert ok_bin is False
    ok_big, _ = validate_uploaded_bytes(b"a" * (MAX_UPLOAD_BYTES + 1), "huge.csv")
    assert ok_big is False
    ok_good, _ = validate_uploaded_bytes(b"col1,col2\n1,2\n", "ok.csv")
    assert ok_good is True


def test_scaler_json_reloads_without_pickle() -> None:
    art = DatasetArtifacts.load("models/cicids")
    assert os.path.exists("models/cicids/scaler.json")
    assert art.scaler.n_features_in_ > 0


def test_notification_failures_are_handled_and_logged() -> None:
    # Port fermé sur 127.0.0.1 pour simuler une erreur SMTP/SMS sans crash applicatif
    bad_smtp = SmtpConfig(
        host="127.0.0.1", port=1, user="", password="", use_tls=False,
        sender="cyberguard@localhost", recipients=("soc@localhost",),
    )
    bad_sms = SmsConfig(
        api_url="http://127.0.0.1:1/sms", api_key="dummy",
        sender="CyberGuard", recipients=("+33600000001",), timeout_s=1.0,
    )
    with tempfile.TemporaryDirectory() as tmp:
        mgr = AlertManager(
            storage=AlertStorage(os.path.join(tmp, "err.db")),
            email_notifier=EmailNotifier(bad_smtp),
            sms_notifier=SmsNotifier(bad_sms),
        )
        res = mgr.process_detection(
            origin="surveillance_web",
            attack_type="SQL Injection",
            confidence=0.95,
            description="Test erreur notification",
            src_ip="10.0.0.99",
            endpoint="/search",
            evidence={"matched_patterns": ["union_select"]},
            notify=True,
        )
        assert {n["channel"]: n["status"] for n in res["notifications"]} == {
            "EMAIL": "FAILED",
            "SMS": "FAILED",
        }
        hist = mgr.list_notifications()
        assert all(h["status"] == "FAILED" for h in hist)


def test_settings_notification_test_buttons_in_streamlit(monkeypatch) -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "notif_ui.db")
        monkeypatch.setenv("CYBERGUARD_ALERTS_DB", db_path)
        monkeypatch.setenv("SMTP_HOST", "smtp.internal.example")
        monkeypatch.setenv("SMTP_PORT", "2525")
        monkeypatch.setenv("SMS_API_URL", "https://sms.internal.example/api")
        app_path = str(Path(__file__).resolve().parents[1] / "app.py")

        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        at.sidebar.radio[0].set_value("Paramètres & Laboratoire").run()
        assert not at.exception

        rendered = " ".join(
            [str(el.value) for el in at.markdown]
            + [str(el.value) for el in at.text]
            + [str(el.value) for el in at.info]
            + [str(el.value) for el in at.warning]
            + [str(el.value) for el in at.success]
            + [str(el.value) for el in at.caption]
        )
        for forbidden in ("smtp.internal.example", "2525", "sms.internal.example", db_path, "SMTP_HOST", "SMTP_FROM", ".env"):
            assert forbidden not in rendered

        email_btn = next(b for b in at.button if "e-mail de test" in b.label)
        monkeypatch.setenv("SMTP_HOST", "")
        monkeypatch.setenv("SMS_API_URL", "")
        email_btn.click().run()
        assert not at.exception

        sms_btn = next(b for b in at.button if "SMS de test" in b.label)
        sms_btn.click().run()
        assert not at.exception


def test_brevo_sms_payload_and_api_key_header() -> None:
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from cyberguard.alerts.models import AlertRecord

    captured: list[dict] = []

    class BrevoMockHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append({"api_key": self.headers.get("api-key"), "body": body})
            self.send_response(201)
            self.end_headers()
            self.wfile.write(b'{"messageId": 123456}')

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), BrevoMockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cfg = SmsConfig(
            api_url=f"http://127.0.0.1:{port}/v3/transactionalSMS/send",
            api_key="xkeysib-test-only",
            sender="CyberGuard",
            recipients=("+33 6 12 34 56 78",),
            provider="brevo",
        )
        alert = AlertRecord(
            origin="surveillance_web",
            attack_type="SQL Injection",
            severity="CRITICAL",
            confidence=0.95,
            description="Test Brevo SMS",
            src_ip="10.0.0.5",
        )
        res = SmsNotifier(cfg).send(alert)
        assert len(res) == 1 and res[0].status == "SENT"
        assert len(captured) == 1
        assert captured[0]["api_key"] == "xkeysib-test-only"
        assert captured[0]["body"]["sender"] == "CyberGuard"
        assert captured[0]["body"]["recipient"] == "33612345678"
        assert captured[0]["body"]["type"] == "transactional"
        assert captured[0]["body"]["unicodeEnabled"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_sms_critical_only_and_session_quota_saves_credits() -> None:
    class DummyResult:
        def __init__(self, ch: str, st: str = "SENT") -> None:
            self.channel, self.recipient_masked, self.status, self.detail = ch, "masked", st, "ok"

    class CountingEmail:
        def __init__(self) -> None:
            self.calls = 0

        def send(self, alert):
            self.calls += 1
            return [DummyResult("EMAIL")]

    class CountingSms:
        def __init__(self) -> None:
            self.calls = 0

        def send(self, alert):
            self.calls += 1
            return [DummyResult("SMS")]

    em, sm = CountingEmail(), CountingSms()
    with tempfile.TemporaryDirectory() as tmp:
        mgr = AlertManager(
            storage=AlertStorage(os.path.join(tmp, "quota.db")),
            email_notifier=em,
            sms_notifier=sm,
            email_min_severity="MEDIUM",
            sms_min_severity="CRITICAL",
            sms_max_per_session=1,
        )
        # 1) Alerte HIGH -> e-mail uniquement, 0 SMS
        r_high = mgr.process_detection(
            origin="surveillance_web",
            attack_type="XSS",
            confidence=0.85,
            description="XSS test",
            src_ip="10.0.0.1",
            endpoint="/comment",
            evidence={"matched_patterns": ["script_tag"]},
            notify=True,
        )
        assert r_high["severity"] == "HIGH"
        assert em.calls == 1 and sm.calls == 0

        # 2) 1re alerte CRITICAL -> e-mail + 1 SMS
        r_crit1 = mgr.process_detection(
            origin="surveillance_web",
            attack_type="SQL Injection",
            confidence=0.95,
            description="SQLi 1",
            src_ip="10.0.0.2",
            endpoint="/search",
            evidence={"matched_patterns": ["union_select"]},
            notify=True,
        )
        assert r_crit1["severity"] == "CRITICAL"
        assert em.calls == 2 and sm.calls == 1

        # 3) 2e alerte CRITICAL distincte -> e-mail envoyé, SMS bloqué par plafond (SKIPPED_QUOTA)
        r_crit2 = mgr.process_detection(
            origin="surveillance_reseau",
            attack_type="DDoS",
            confidence=0.95,
            description="DDoS 2",
            src_ip="10.0.0.3",
            dst_port=80,
            evidence={"packets_per_sec": 5000.0},
            notify=True,
        )
        assert r_crit2["severity"] == "CRITICAL"
        assert em.calls == 3 and sm.calls == 1
        assert {"channel": "SMS", "status": "SKIPPED_QUOTA", "detail": "Plafond SMS par session atteint (1)"} in r_crit2["notifications"]


def test_email_sender_display_name_is_cyberguard() -> None:
    from cyberguard.alerts.models import AlertRecord
    from tests.test_phase3_modules import _start_local_smtp_server

    port, msgs, thread = _start_local_smtp_server()
    cfg = SmtpConfig(
        host="127.0.0.1",
        port=port,
        user="",
        password="",
        use_tls=False,
        sender="alerts@example.com",
        recipients=("soc@example.com",),
        sender_name="CyberGuard",
    )
    alert = AlertRecord(
        origin="surveillance_reseau",
        attack_type="PortScan",
        severity="MEDIUM",
        confidence=0.88,
        description="Test nom expediteur",
        src_ip="10.0.0.8",
    )
    res = EmailNotifier(cfg).send(alert)
    thread.join(timeout=3.0)
    assert res[0].status == "SENT"
    assert len(msgs) == 1
    assert "From: CyberGuard <alerts@example.com>" in msgs[0]


def test_dynamic_email_recipients_management_and_delivery() -> None:
    from tests.test_phase3_modules import _start_local_smtp_server

    port, msgs, thread = _start_local_smtp_server()
    cfg = SmtpConfig(
        host="127.0.0.1",
        port=port,
        user="",
        password="",
        use_tls=False,
        sender="alerts@example.com",
        recipients=("owner@example.com",),
        sender_name="CyberGuard",
    )
    with tempfile.TemporaryDirectory() as tmp:
        mgr = AlertManager(
            storage=AlertStorage(os.path.join(tmp, "recips.db")),
            email_notifier=EmailNotifier(cfg),
        )
        assert mgr.get_email_recipients() == ("owner@example.com",)

        with pytest.raises(ValueError):
            mgr.add_email_recipient("adresse-invalide")
        with pytest.raises(ValueError):
            mgr.add_email_recipient("evil@a.com\r\nBcc: x@b.com")

        updated = mgr.add_email_recipient("collegue@example.com")
        assert updated == ("owner@example.com", "collegue@example.com")

        with pytest.raises(ValueError):
            mgr.add_email_recipient("COLLEGUE@example.com")

        res = mgr.process_detection(
            origin="surveillance_web",
            attack_type="SQL Injection",
            confidence=0.95,
            description="Test destinataires dynamiques",
            src_ip="10.0.0.15",
            endpoint="/search",
            evidence={"matched_patterns": ["union_select"]},
            notify=True,
        )
        thread.join(timeout=3.0)
        assert res["notifications"][0]["status"] == "SENT"
        assert len(msgs) == 1
        assert "owner@example.com" in msgs[0]
        assert "collegue@example.com" in msgs[0]

        after_rm = mgr.remove_email_recipient("owner@example.com")
        assert after_rm == ("collegue@example.com",)


def test_add_email_recipient_via_streamlit_ui(monkeypatch) -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "ui_recips.db")
        monkeypatch.setenv("CYBERGUARD_ALERTS_DB", db_path)
        monkeypatch.setenv("ALERT_EMAIL_TO", "initial@exemple.com")
        app_path = str(Path(__file__).resolve().parents[1] / "app.py")

        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        at.sidebar.radio[0].set_value("Paramètres & Laboratoire").run()
        assert not at.exception

        email_input = next(t for t in at.text_input if t.key == "settings_recips_new_email")
        email_input.set_value("invite@exemple.com").run()
        add_btn = next(b for b in at.button if b.key == "settings_recips_add_btn")
        add_btn.click().run()
        assert not at.exception

        mgr = AlertManager(storage=AlertStorage(db_path))
        assert "invite@exemple.com" in mgr.get_email_recipients()


def test_professional_email_includes_html_evidence_mitre_and_actions() -> None:
    from email import message_from_string
    from cyberguard.alerts.models import AlertRecord
    from tests.test_phase3_modules import _start_local_smtp_server

    port, msgs, thread = _start_local_smtp_server()
    cfg = SmtpConfig(
        host="127.0.0.1",
        port=port,
        user="",
        password="",
        use_tls=False,
        sender="alerts@example.com",
        recipients=("soc@example.com",),
        sender_name="CyberGuard",
    )
    alert = AlertRecord(
        origin="surveillance_web",
        attack_type="SQL Injection",
        severity="CRITICAL",
        confidence=0.96,
        description="Charge <script>alert(1)</script> UNION SELECT sur /search",
        src_ip="192.168.10.20",
        dst_ip="10.0.0.5",
        dst_port=443,
        endpoint="/search",
        rule_id="WEB_SQLI",
        mitre_tactic_id="TA0001",
        mitre_tactic_name="Initial Access",
        mitre_technique_id="T1190",
        mitre_technique_name="Exploit Public-Facing Application",
        mitre_justification="Motif SQLi union_select observé sur endpoint public /search.",
        evidence={"matched_patterns": ["union_select"], "sample_uri": "/search?q=<script>1</script>"},
    )
    res = EmailNotifier(cfg).send(alert)
    thread.join(timeout=3.0)
    assert res[0].status == "SENT"
    parsed = message_from_string(msgs[0])
    assert parsed.is_multipart()
    parts = {p.get_content_type(): p.get_payload(decode=True).decode("utf-8") for p in parsed.walk() if p.get_content_maintype() == "text"}
    assert "text/plain" in parts and "text/html" in parts
    plain = parts["text/plain"]
    html_part = parts["text/html"]
    assert "T1190" in plain and "Motif SQLi union_select" in plain
    assert "union_select" in plain and "ACTIONS RECOMMANDÉES" in plain
    assert "<script>" not in html_part
    assert "&lt;script&gt;" in html_part
    assert "Actions recommandées" in html_part


def test_supabase_storage_crud_and_fallback(monkeypatch) -> None:
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import parse_qs, urlparse
    from cyberguard.alerts import SupabaseStorage

    state: dict[str, list[dict]] = {
        "alerts": [],
        "notification_history": [],
        "analysis_runs": [],
        "app_settings": [],
    }

    class MockSupabase(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            u = urlparse(self.path)
            tbl = u.path.rsplit("/", 1)[-1]
            if tbl not in state:
                self.send_response(404)
                self.end_headers()
                return
            qs = parse_qs(u.query)
            rows = list(state[tbl])
            if tbl == "app_settings" and "key" in qs:
                k = qs["key"][0].replace("eq.", "")
                rows = [r for r in rows if r["key"] == k]
            elif tbl == "alerts" and "fingerprint" in qs:
                fp = qs["fingerprint"][0].replace("eq.", "")
                rows = [r for r in rows if r["fingerprint"] == fp]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(rows).encode("utf-8"))

        def do_POST(self) -> None:
            u = urlparse(self.path)
            tbl = u.path.rsplit("/", 1)[-1]
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if tbl == "app_settings":
                state[tbl] = [r for r in state[tbl] if r["key"] != body["key"]]
            state[tbl].append(body)
            self.send_response(201)
            self.end_headers()

        def do_PATCH(self) -> None:
            u = urlparse(self.path)
            tbl = u.path.rsplit("/", 1)[-1]
            qs = parse_qs(u.query)
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            aid = qs["alert_id"][0].replace("eq.", "")
            updated = []
            for r in state[tbl]:
                if r["alert_id"] == aid:
                    r.update(body)
                    updated.append(r)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(updated).encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), MockSupabase)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        sb = SupabaseStorage(f"http://127.0.0.1:{port}", "sb_publishable_test_only")
        ok, msg = sb.check_connection()
        assert ok is True and msg == "Connecté"

        mgr = AlertManager(storage=sb, dedup_window_seconds=300)
        assert mgr.storage_backend == "supabase"
        mgr.set_setting_email = mgr.add_email_recipient("soc@exemple.com")
        assert "soc@exemple.com" in mgr.get_email_recipients()

        r1 = mgr.process_detection(
            origin="surveillance_web",
            attack_type="SQL Injection",
            confidence=0.95,
            description="Test Supabase",
            src_ip="10.0.0.20",
            endpoint="/search",
            evidence={"matched_patterns": ["union_select"]},
            notify=False,
        )
        assert r1["deduplicated"] is False
        assert mgr.update_alert_status(r1["alert_id"], "confirmee") is True
        assert mgr.list_alerts()[0]["status"] == "confirmee"

        # Repli SQLite propre si port inaccessible / tables manquantes
        monkeypatch.setenv("SUPABASE_URL", "http://127.0.0.1:1")
        monkeypatch.setenv("SUPABASE_KEY", "sb_publishable_test_only")
        monkeypatch.setenv("CYBERGUARD_USE_SUPABASE", "true")
        with tempfile.TemporaryDirectory() as tmp:
            monkeypatch.setenv("CYBERGUARD_ALERTS_DB", os.path.join(tmp, "repli.db"))
            mgr_fb = AlertManager()
            assert mgr_fb.storage_backend == "sqlite_fallback"
    finally:
        srv.shutdown()
        srv.server_close()
