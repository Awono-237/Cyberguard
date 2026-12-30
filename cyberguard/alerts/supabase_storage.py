"""Stockage distant Supabase (PostgREST via requests) compatible AlertStorage."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .models import AlertRecord

SCIENTIFIC_RESULTS_SETTING_KEY = "halbouni_hybrid_results_v1"


class SupabaseStorage:
    """Client REST Supabase implémentant la même interface que AlertStorage."""

    def __init__(self, url: str, api_key: str, timeout_s: float = 15.0) -> None:
        self.url = url.strip().rstrip("/")
        self.api_key = api_key.strip()
        self.timeout_s = float(timeout_s)
        self.rest_base = f"{self.url}/rest/v1"
        self.db_path = f"supabase://{self.url.split('//')[-1]}"
        self._session = requests.Session()
        retry = Retry(
            total=4,
            connect=4,
            read=4,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET", "POST", "PATCH", "DELETE"]),
        )
        adapter = HTTPAdapter(max_retries=retry)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        self._session.headers.update(self._headers())
        self._settings_cache: dict[str, tuple[float, str | None]] = {}

    def _headers(self, prefer: str | None = None) -> dict[str, str]:
        h = {
            "apikey": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        # Les clés secrètes / JWT legacy utilisent Authorization: Bearer ; les clés sb_publishable_ utilisent apikey
        if not self.api_key.startswith("sb_publishable_"):
            h["Authorization"] = f"Bearer {self.api_key}"
        if prefer:
            h["Prefer"] = prefer
        return h

    def _req(
        self,
        method: str,
        table: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        prefer: str | None = None,
    ) -> requests.Response:
        extra_headers = {"Prefer": prefer} if prefer else None
        return self._session.request(
            method,
            f"{self.rest_base}/{table}",
            headers=extra_headers,
            params=params,
            json=json_body,
            timeout=self.timeout_s,
        )

    def check_connection(self) -> tuple[bool, str]:
        """Vérifie la joignabilité et la présence des 4 tables attendues dans Supabase."""
        required = ("alerts", "notification_history", "analysis_runs", "app_settings")
        missing: list[str] = []
        try:
            for tbl in required:
                r = self._req("GET", tbl, params={"select": "*", "limit": "1"})
                if r.status_code == 200:
                    continue
                if r.status_code == 404 or "PGRST205" in r.text:
                    missing.append(tbl)
                    continue
                if r.status_code in (401, 403):
                    return False, f"Accès refusé sur '{tbl}' (HTTP {r.status_code} : vérifier clé/RLS)."
                return False, f"Erreur Supabase HTTP {r.status_code} sur '{tbl}'."
        except Exception as exc:
            return False, f"Connexion Supabase impossible : {type(exc).__name__}"

        if missing:
            return False, f"Tables absentes dans Supabase : {', '.join(missing)} (exécuter docs/supabase_schema.sql)."
        return True, "Connecté"

    def insert_alert(self, alert: AlertRecord) -> None:
        payload = {
            "alert_id": alert.alert_id,
            "timestamp": alert.timestamp,
            "last_seen": alert.last_seen,
            "origin": alert.origin,
            "attack_type": alert.attack_type,
            "severity": alert.severity,
            "confidence": float(alert.confidence),
            "src_ip": alert.src_ip,
            "dst_ip": alert.dst_ip,
            "dst_port": alert.dst_port,
            "endpoint": alert.endpoint,
            "rule_id": alert.rule_id,
            "description": alert.description,
            "mitre_tactic_id": alert.mitre_tactic_id,
            "mitre_tactic_name": alert.mitre_tactic_name,
            "mitre_technique_id": alert.mitre_technique_id,
            "mitre_technique_name": alert.mitre_technique_name,
            "mitre_justification": alert.mitre_justification,
            "status": alert.status,
            "occurrence_count": int(alert.occurrence_count),
            "fingerprint": alert.fingerprint,
            "evidence_json": json.dumps(alert.evidence, ensure_ascii=False, default=str),
        }
        r = self._req("POST", "alerts", json_body=payload, prefer="return=minimal")
        r.raise_for_status()

    def find_recent_by_fingerprint(
        self,
        fingerprint: str,
        window_seconds: int,
        reference_iso: str,
    ) -> dict[str, Any] | None:
        if window_seconds <= 0:
            return None
        ref_dt = datetime.fromisoformat(reference_iso)
        cutoff = (ref_dt - timedelta(seconds=window_seconds)).astimezone(timezone.utc).isoformat(timespec="seconds")
        r = self._req(
            "GET",
            "alerts",
            params={
                "fingerprint": f"eq.{fingerprint}",
                "last_seen": f"gte.{cutoff}",
                "status": "neq.resolue",
                "order": "last_seen.desc",
                "limit": "1",
            },
        )
        r.raise_for_status()
        rows = r.json()
        return rows[0] if rows else None

    def increment_occurrence(self, alert_id: str, last_seen: str) -> int:
        cur = self._req("GET", "alerts", params={"alert_id": f"eq.{alert_id}", "select": "occurrence_count", "limit": "1"})
        cur.raise_for_status()
        rows = cur.json()
        new_count = (int(rows[0]["occurrence_count"]) if rows else 0) + 1
        upd = self._req(
            "PATCH",
            "alerts",
            params={"alert_id": f"eq.{alert_id}"},
            json_body={"occurrence_count": new_count, "last_seen": last_seen},
            prefer="return=minimal",
        )
        upd.raise_for_status()
        return new_count

    def update_status(self, alert_id: str, new_status: str) -> bool:
        r = self._req(
            "PATCH",
            "alerts",
            params={"alert_id": f"eq.{alert_id}"},
            json_body={"status": new_status},
            prefer="return=representation",
        )
        r.raise_for_status()
        return len(r.json()) > 0

    def record_notification(
        self,
        alert_id: str,
        timestamp: str,
        channel: str,
        recipient_masked: str,
        status: str,
        detail: str,
    ) -> None:
        r = self._req(
            "POST",
            "notification_history",
            json_body={
                "alert_id": alert_id,
                "timestamp": timestamp,
                "channel": channel,
                "recipient_masked": recipient_masked,
                "status": status,
                "detail": detail,
            },
            prefer="return=minimal",
        )
        r.raise_for_status()

    def list_alerts(
        self,
        limit: int = 200,
        origin: str | None = None,
        severity: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"order": "last_seen.desc", "limit": str(int(limit))}
        if origin:
            params["origin"] = f"eq.{origin}"
        if severity:
            params["severity"] = f"eq.{severity}"
        r = self._req("GET", "alerts", params=params)
        r.raise_for_status()
        out = []
        for row in r.json():
            d = dict(row)
            d["evidence"] = json.loads(d.pop("evidence_json", "{}") or "{}")
            out.append(d)
        return out

    def list_notifications(self, limit: int = 200) -> list[dict[str, Any]]:
        r = self._req(
            "GET",
            "notification_history",
            params={"order": "id.desc", "limit": str(int(limit))},
        )
        r.raise_for_status()
        return r.json()

    def get_stats(self) -> dict[str, Any]:
        alerts = self.list_alerts(limit=1000)
        runs = self.list_analysis_runs(limit=1000)
        by_sev: dict[str, int] = {}
        by_orig: dict[str, int] = {}
        by_type: dict[str, int] = {}
        for a in alerts:
            by_sev[a["severity"]] = by_sev.get(a["severity"], 0) + 1
            by_orig[a["origin"]] = by_orig.get(a["origin"], 0) + 1
            by_type[a["attack_type"]] = by_type.get(a["attack_type"], 0) + 1
        return {
            "total_alerts": len(alerts),
            "total_events_analyzed": sum(int(r.get("events_count", 0)) for r in runs),
            "by_severity": by_sev,
            "by_origin": by_orig,
            "by_attack_type": by_type,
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
        r = self._req(
            "POST",
            "analysis_runs",
            json_body={
                "timestamp": timestamp,
                "origin": origin,
                "source_name": source_name,
                "events_count": int(events_count),
                "detections_count": int(detections_count),
                "engine_used": engine_used,
            },
            prefer="return=minimal",
        )
        r.raise_for_status()

    def list_analysis_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        r = self._req(
            "GET",
            "analysis_runs",
            params={"order": "id.desc", "limit": str(int(limit))},
        )
        r.raise_for_status()
        return r.json()

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        cached = self._settings_cache.get(key)
        now = time.monotonic()
        if cached is not None and (now - cached[0]) < 20.0:
            return cached[1] if cached[1] is not None else default
        r = self._req("GET", "app_settings", params={"key": f"eq.{key}", "select": "value", "limit": "1"})
        r.raise_for_status()
        rows = r.json()
        val = str(rows[0]["value"]) if rows else None
        self._settings_cache[key] = (now, val)
        return val if val is not None else default

    def set_setting(self, key: str, value: str) -> None:
        val_str = str(value)
        r = self._req(
            "POST",
            "app_settings",
            params={"on_conflict": "key"},
            json_body={"key": key, "value": val_str},
            prefer="resolution=merge-duplicates,return=minimal",
        )
        r.raise_for_status()
        self._settings_cache[key] = (time.monotonic(), val_str)

    def save_scientific_results(self, payload: dict[str, Any]) -> None:
        """Persiste les résultats scientifiques 3-datasets (JSON) dans Supabase (app_settings)."""
        self.set_setting(
            SCIENTIFIC_RESULTS_SETTING_KEY,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )

    def load_scientific_results(self) -> dict[str, Any] | None:
        """Charge les résultats scientifiques 3-datasets depuis Supabase (app_settings)."""
        raw = self.get_setting(SCIENTIFIC_RESULTS_SETTING_KEY)
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception:
            return None
