"""Tests contrôlés Phase 3 : Surveillance réseau/web, MITRE ATT&CK et alertes SMTP/SMS."""

from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from config.settings import SmsConfig, SmtpConfig
from cyberguard.alerts import AlertManager, AlertStorage, EmailNotifier, SmsNotifier, classify_severity
from cyberguard.datasets import generate_synthetic_dataset
from cyberguard.mitre import map_detection_to_mitre, summarize_mitre_mappings
from cyberguard.network import NetworkMonitor, parse_zeek_conn_log, zeek_to_canonical_flows
from cyberguard.pipeline import load_pipeline
from cyberguard.web import WebMonitor


def _start_local_smtp_server() -> tuple[int, list[str], threading.Thread]:
    """Démarre un serveur SMTP local isolé sur 127.0.0.1 pour tester smtplib réellement."""
    received_messages: list[str] = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    port = srv.getsockname()[1]

    def _serve() -> None:
        srv.settimeout(5.0)
        try:
            conn, _ = srv.accept()
            with conn:
                conn.sendall(b"220 localhost SimpleSMTP\r\n")
                in_data = False
                data_buf: list[str] = []
                buf = ""
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    while "\r\n" in buf:
                        line, buf = buf.split("\r\n", 1)
                        if in_data:
                            if line == ".":
                                received_messages.append("\n".join(data_buf))
                                data_buf.clear()
                                in_data = False
                                conn.sendall(b"250 OK queued\r\n")
                            else:
                                data_buf.append(line)
                        else:
                            upper = line.upper()
                            if upper.startswith("EHLO") or upper.startswith("HELO"):
                                conn.sendall(b"250-localhost\r\n250 OK\r\n")
                            elif upper.startswith("MAIL FROM") or upper.startswith("RCPT TO"):
                                conn.sendall(b"250 OK\r\n")
                            elif upper == "DATA":
                                in_data = True
                                conn.sendall(b"354 End data with <CR><LF>.<CR><LF>\r\n")
                            elif upper == "QUIT":
                                conn.sendall(b"221 Bye\r\n")
                                return
                            else:
                                conn.sendall(b"250 OK\r\n")
        finally:
            srv.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return port, received_messages, t


def _start_local_sms_server() -> tuple[int, list[dict], HTTPServer]:
    """Démarre une API SMS HTTP locale isolée sur 127.0.0.1."""
    captured: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append({"auth": self.headers.get("Authorization"), "body": body})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"queued"}')

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return port, captured, server


def test_zeek_collection_and_network_behavioral_detections() -> None:
    zeek_lines = [
        "#separator \\x09",
        "#set_separator\t,",
        "#empty_field\t(empty)",
        "#unset_field\t-",
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\tduration\torig_bytes\tresp_bytes\tconn_state\thistory\torig_pkts\tresp_pkts",
        # Scan de ports depuis 10.0.0.50 (7 ports distincts)
        *[
            f"170000000{i}.0\tu{i}\t10.0.0.50\t4000{i}\t10.0.0.10\t{20 + i * 10}\ttcp\t-\t0.01\t0\t0\tS0\tS\t1\t0"
            for i in range(7)
        ],
        # Brute force SSH depuis 10.0.0.60 (6 tentatives vers port 22)
        *[
            f"170000001{i}.0\tbf{i}\t10.0.0.60\t5000{i}\t10.0.0.10\t22\ttcp\tssh\t0.10\t120\t80\tREJ\tSr\t3\t2"
            for i in range(6)
        ],
        # Trafic DoS haut débit depuis 10.0.0.70
        "1700000020.0\tdos1\t10.0.0.70\t60001\t10.0.0.10\t80\ttcp\thttp\t0.50\t2000000\t1000\tSF\tShADaf\t5000\t10",
    ]
    df_zeek = parse_zeek_conn_log(zeek_lines)
    df_canon = zeek_to_canonical_flows(df_zeek)
    assert len(df_canon) == 14
    assert "Flow Packets/s" in df_canon.columns

    with tempfile.TemporaryDirectory() as tmp:
        mgr = AlertManager(storage=AlertStorage(os.path.join(tmp, "alerts.db")))
        monitor = NetworkMonitor(alert_manager=mgr)
        res = monitor.analyze(df_canon, origin="surveillance_reseau", notify=False)

        types = {d["attack_type"] for d in res["behavioral_detections"]}
        assert "PortScan" in types
        assert "SSH-Patator" in types
        assert "DoS" in types
        assert res["cnn_lstm_executed"] is False  # Schéma Zeek partiel correctement signalé
        alerts = mgr.list_alerts()
        assert all(a["origin"] == "surveillance_reseau" for a in alerts)
        assert any(a["mitre_technique_id"] == "T1046" for a in alerts)
        assert any(a["mitre_technique_id"] == "T1110.001" for a in alerts)
        assert any(a["mitre_technique_id"] == "T1498" for a in alerts)


def test_network_transmission_to_cnn_lstm_pipeline() -> None:
    model_dir = os.path.join("models", "cicids")
    if not os.path.exists(os.path.join(model_dir, "dataset_artifacts.json")):
        pytest.skip("Artefacts models/cicids absents.")

    bundle = load_pipeline(model_dir)
    real_ddos_pq = os.path.join("data", "raw", "cicids2017", "DDoS-Friday-no-metadata.parquet")
    if not bundle.artifacts.is_synthetic and os.path.exists(real_ddos_pq):
        import pandas as pd

        df_sim = pd.read_parquet(real_ddos_pq).tail(150).drop(columns=["Label"], errors="ignore").reset_index(drop=True)
    elif not bundle.artifacts.is_synthetic:
        from cyberguard.pipeline import train_and_evaluate

        with tempfile.TemporaryDirectory() as m_tmp:
            res_tr = train_and_evaluate(
                dataset="cicids", demo=True, n_demo=1800, epochs=2, models_dir=m_tmp, fast_mode=True
            )
            bundle = res_tr["bundle"]
            df_sim = generate_synthetic_dataset("cicids", n_total=350, seed=123)
    else:
        df_sim = generate_synthetic_dataset("cicids", n_total=350, seed=123)

    with tempfile.TemporaryDirectory() as tmp:
        mgr = AlertManager(storage=AlertStorage(os.path.join(tmp, "alerts.db")))
        monitor = NetworkMonitor(bundle=bundle, alert_manager=mgr)
        res = monitor.analyze(df_sim, origin="simulation", notify=False)
        assert res["cnn_lstm_executed"] is True
        assert res["ai_raw"] is not None
        assert len(res["ai_detections"]) > 0
        assert all(a["origin"] == "simulation" for a in mgr.list_alerts())


def test_web_monitoring_independent_from_network_cnn_lstm() -> None:
    http_logs = [
        '192.168.10.5 - - [28/Nov/2026:00:10:00 +0100] "GET /index.html HTTP/1.1" 200 1024 "-" "Mozilla/5.0"',
        '192.168.10.20 - - [28/Nov/2026:00:10:01 +0100] "GET /search?q=%27%20OR%201%3D1-- HTTP/1.1" 500 512 "-" "Mozilla/5.0"',
        '192.168.10.21 - - [28/Nov/2026:00:10:02 +0100] "GET /comment?msg=%3Cscript%3Ealert(1)%3C/script%3E HTTP/1.1" 200 300 "-" "Mozilla/5.0"',
        '192.168.10.22 - - [28/Nov/2026:00:10:03 +0100] "GET /download?file=../../etc/passwd HTTP/1.1" 403 128 "-" "curl/8.0"',
        '192.168.10.23 - - [28/Nov/2026:00:10:04 +0100] "GET /products?id=1 HTTP/1.1" 200 900 "-" "sqlmap/1.7"',
        *[
            f'192.168.10.24 - - [28/Nov/2026:00:10:0{5 + i} +0100] "POST /login HTTP/1.1" 401 128 "-" "Python-urllib"'
            for i in range(6)
        ],
    ]

    with tempfile.TemporaryDirectory() as tmp:
        mgr = AlertManager(storage=AlertStorage(os.path.join(tmp, "web_alerts.db")))
        web = WebMonitor(alert_manager=mgr)
        res = web.analyze(http_logs, origin="surveillance_web", notify=False)

        detected_types = {d["attack_type"] for d in res["detections"]}
        assert "SQL Injection" in detected_types
        assert "XSS" in detected_types
        assert "Directory Traversal" in detected_types
        assert "Brute Force HTTP" in detected_types
        assert "Comportement HTTP suspect" in detected_types

        alerts = mgr.list_alerts()
        assert all(a["origin"] == "surveillance_web" for a in alerts)
        techs = {a["mitre_technique_id"] for a in alerts if a["mitre_technique_id"]}
        assert {"T1190", "T1059.007", "T1083", "T1110.001", "T1595.002"}.issubset(techs)


def test_mitre_requires_sufficient_technical_evidence() -> None:
    m_ok = map_detection_to_mitre(
        "PortScan", "surveillance_reseau", {"distinct_ports": 12, "confidence": 0.90}
    )
    assert m_ok.mapped is True
    assert m_ok.technique_id == "T1046"

    # Sans preuve suffisante, aucune technique MITRE ne doit être attribuée
    m_weak = map_detection_to_mitre(
        "PortScan", "surveillance_reseau", {"distinct_ports": 1, "confidence": 0.30}
    )
    assert m_weak.mapped is False
    assert m_weak.technique_id is None

    m_generic = map_detection_to_mitre(
        "Anomalie réseau", "surveillance_reseau", {"confidence": 0.65}
    )
    assert m_generic.mapped is False
    assert len(summarize_mitre_mappings([m_ok, m_weak, m_generic])) == 1


def test_alert_manager_smtp_sms_and_deduplication() -> None:
    smtp_port, smtp_msgs, smtp_thread = _start_local_smtp_server()
    sms_port, sms_reqs, sms_server = _start_local_sms_server()

    try:
        smtp_cfg = SmtpConfig(
            host="127.0.0.1",
            port=smtp_port,
            user="",
            password="",
            use_tls=False,
            sender="cyberguard@localhost",
            recipients=("soc@localhost",),
        )
        sms_cfg = SmsConfig(
            api_url=f"http://127.0.0.1:{sms_port}/sms",
            api_key="test-token-only",
            sender="CyberGuard",
            recipients=("+33600000001",),
        )
        assert classify_severity("SQL Injection", 0.92) == "CRITICAL"

        with tempfile.TemporaryDirectory() as tmp:
            mgr = AlertManager(
                storage=AlertStorage(os.path.join(tmp, "notif.db")),
                email_notifier=EmailNotifier(smtp_cfg),
                sms_notifier=SmsNotifier(sms_cfg),
                dedup_window_seconds=300,
            )

            # 1er incident : doit déclencher EMAIL + SMS
            r1 = mgr.process_detection(
                origin="surveillance_web",
                attack_type="SQL Injection",
                confidence=0.92,
                description="UNION SELECT détecté sur /search",
                src_ip="192.168.50.10",
                endpoint="/search",
                rule_id="WEB_SQLI",
                evidence={"matched_patterns": ["union_select"]},
                notify=True,
            )
            assert r1["deduplicated"] is False
            assert r1["severity"] == "CRITICAL"
            assert {n["channel"]: n["status"] for n in r1["notifications"]} == {
                "EMAIL": "SENT",
                "SMS": "SENT",
            }

            # 2e incident identique dans la fenêtre : doit être dédupliqué sans renvoi SMTP/SMS
            r2 = mgr.process_detection(
                origin="surveillance_web",
                attack_type="SQL Injection",
                confidence=0.94,
                description="UNION SELECT détecté sur /search",
                src_ip="192.168.50.10",
                endpoint="/search",
                rule_id="WEB_SQLI",
                evidence={"matched_patterns": ["union_select"]},
                notify=True,
            )
            assert r2["deduplicated"] is True
            assert r2["occurrence_count"] == 2
            assert r2["notifications"] == []

            smtp_thread.join(timeout=3.0)
            assert len(smtp_msgs) == 1
            assert "SQL Injection" in smtp_msgs[0]
            assert "T1190" in smtp_msgs[0]
            assert len(sms_reqs) == 1
            assert sms_reqs[0]["auth"] == "Bearer test-token-only"

            hist = mgr.list_notifications()
            statuses = [h["status"] for h in hist]
            assert "SENT" in statuses
            assert "SKIPPED_DEDUP" in statuses
    finally:
        sms_server.shutdown()
        sms_server.server_close()
