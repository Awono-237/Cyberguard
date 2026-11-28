"""Persistance SQLite locale des alertes et de l'historique des notifications."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

from .models import AlertRecord


class AlertStorage:
    """Stockage SQLite léger (stdlib) pour alertes, déduplication et audit notifications."""

    def __init__(self, db_path: str = "data/cyberguard_alerts.db") -> None:
        self.db_path = db_path
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    attack_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    src_ip TEXT,
                    dst_ip TEXT,
                    dst_port INTEGER,
                    endpoint TEXT,
                    rule_id TEXT,
                    description TEXT NOT NULL,
                    mitre_tactic_id TEXT,
                    mitre_tactic_name TEXT,
                    mitre_technique_id TEXT,
                    mitre_technique_name TEXT,
                    mitre_justification TEXT,
                    status TEXT NOT NULL,
                    occurrence_count INTEGER NOT NULL DEFAULT 1,
                    fingerprint TEXT NOT NULL,
                    evidence_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_fp ON alerts (fingerprint, last_seen)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notification_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    recipient_masked TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    FOREIGN KEY (alert_id) REFERENCES alerts (alert_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    events_count INTEGER NOT NULL,
                    detections_count INTEGER NOT NULL,
                    engine_used TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

    def insert_alert(self, alert: AlertRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, timestamp, last_seen, origin, attack_type, severity,
                    confidence, src_ip, dst_ip, dst_port, endpoint, rule_id, description,
                    mitre_tactic_id, mitre_tactic_name, mitre_technique_id,
                    mitre_technique_name, mitre_justification, status,
                    occurrence_count, fingerprint, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.timestamp,
                    alert.last_seen,
                    alert.origin,
                    alert.attack_type,
                    alert.severity,
                    float(alert.confidence),
                    alert.src_ip,
                    alert.dst_ip,
                    alert.dst_port,
                    alert.endpoint,
                    alert.rule_id,
                    alert.description,
                    alert.mitre_tactic_id,
                    alert.mitre_tactic_name,
                    alert.mitre_technique_id,
                    alert.mitre_technique_name,
                    alert.mitre_justification,
                    alert.status,
                    int(alert.occurrence_count),
                    alert.fingerprint,
                    json.dumps(alert.evidence, ensure_ascii=False, default=str),
                ),
            )

    def find_recent_by_fingerprint(
        self,
        fingerprint: str,
        window_seconds: int,
        reference_iso: str,
    ) -> dict[str, Any] | None:
        """Retourne l'alerte active la plus récente correspondant à l'empreinte dans la fenêtre."""
        if window_seconds <= 0:
            return None
        ref_dt = datetime.fromisoformat(reference_iso)
        cutoff = (ref_dt - timedelta(seconds=window_seconds)).astimezone(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM alerts
                WHERE fingerprint = ? AND last_seen >= ? AND status != 'resolue'
                ORDER BY last_seen DESC LIMIT 1
                """,
                (fingerprint, cutoff),
            ).fetchone()
            return dict(row) if row else None

    def increment_occurrence(self, alert_id: str, last_seen: str) -> int:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE alerts
                SET occurrence_count = occurrence_count + 1, last_seen = ?
                WHERE alert_id = ?
                """,
                (last_seen, alert_id),
            )
            row = conn.execute(
                "SELECT occurrence_count FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            return int(row["occurrence_count"]) if row else 1

    def update_status(self, alert_id: str, new_status: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE alerts SET status = ? WHERE alert_id = ?",
                (new_status, alert_id),
            )
            return cur.rowcount > 0

    def record_notification(
        self,
        alert_id: str,
        timestamp: str,
        channel: str,
        recipient_masked: str,
        status: str,
        detail: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO notification_history (
                    alert_id, timestamp, channel, recipient_masked, status, detail
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (alert_id, timestamp, channel, recipient_masked, status, detail),
            )

    def list_alerts(
        self,
        limit: int = 200,
        origin: str | None = None,
        severity: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses, params = [], []
        if origin:
            clauses.append("origin = ?")
            params.append(origin)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM alerts {where} ORDER BY last_seen DESC LIMIT ?",
                params,
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["evidence"] = json.loads(d.pop("evidence_json", "{}"))
                out.append(d)
            return out

    def list_notifications(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM notification_history ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            total_events = conn.execute(
                "SELECT COALESCE(SUM(events_count), 0) FROM analysis_runs"
            ).fetchone()[0]
            by_sev = dict(
                conn.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity").fetchall()
            )
            by_orig = dict(
                conn.execute("SELECT origin, COUNT(*) FROM alerts GROUP BY origin").fetchall()
            )
            by_type = dict(
                conn.execute("SELECT attack_type, COUNT(*) FROM alerts GROUP BY attack_type").fetchall()
            )
            by_notif = dict(
                conn.execute("SELECT status, COUNT(*) FROM notification_history GROUP BY status").fetchall()
            )
        return {
            "total_alerts": int(total),
            "total_events_analyzed": int(total_events),
            "by_severity": by_sev,
            "by_origin": by_orig,
            "by_attack_type": by_type,
            "notifications_by_status": by_notif,
        }

    def record_analysis_run(
        self,
        timestamp: str,
        origin: str,
        source_name: str,
        events_count: int,
        detections_count: int,
        engine_used: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_runs (
                    timestamp, origin, source_name, events_count, detections_count, engine_used
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (timestamp, origin, source_name, int(events_count), int(detections_count), engine_used),
            )

    def list_analysis_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_runs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO app_settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )
