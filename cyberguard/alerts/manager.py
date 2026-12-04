"""Gestionnaire central des alertes : gravité, déduplication, MITRE et notifications."""

from __future__ import annotations

from dataclasses import replace
import json
import os
import re
from typing import Any

from config.settings import CyberGuardSettings, reload_env_settings
from cyberguard.mitre import MitreMapping, map_detection_to_mitre

from .models import SEVERITY_ORDER, AlertRecord, classify_severity, utc_now_iso
from .notifiers import EmailNotifier, NotificationResult, SmsNotifier
from .storage import AlertStorage
from .supabase_storage import SupabaseStorage

EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
MAX_EMAIL_RECIPIENTS = 20
SETTING_EMAIL_RECIPIENTS = "alert_email_recipients"


def validate_email_address(email: str) -> str:
    """Valide et normalise une adresse e-mail (sans injection d'en-tête SMTP)."""
    cleaned = (email or "").strip()
    if not cleaned or len(cleaned) > 254 or any(ch in cleaned for ch in ("\r", "\n", "\x00", ",", ";")):
        raise ValueError("Adresse e-mail invalide.")
    if not EMAIL_RE.match(cleaned):
        raise ValueError(f"Format d'adresse e-mail invalide : {cleaned}")
    return cleaned


class AlertManager:
    """Enregistre les alertes, évite les doublons et orchestre SMTP / API SMS."""

    def __init__(
        self,
        storage: AlertStorage | SupabaseStorage | None = None,
        email_notifier: EmailNotifier | None = None,
        sms_notifier: SmsNotifier | None = None,
        dedup_window_seconds: int | None = None,
        email_min_severity: str | None = None,
        sms_min_severity: str | None = None,
        email_max_per_session: int | None = None,
        sms_max_per_session: int | None = None,
    ) -> None:
        settings = CyberGuardSettings.from_env()
        self.storage_backend = "sqlite"
        self.storage_status = "SQLite local"
        if storage is not None:
            self.storage = storage
            self.storage_backend = "supabase" if isinstance(storage, SupabaseStorage) else "sqlite"
            self.storage_status = "Connecté" if self.storage_backend == "supabase" else "SQLite local"
        else:
            default_db = os.path.normpath("data/cyberguard_alerts.db")
            is_custom_test_db = os.path.normpath(settings.alerts_db_path) != default_db
            force_sb = os.getenv("CYBERGUARD_USE_SUPABASE", "").strip().lower() == "true"
            if settings.supabase.is_configured and (force_sb or not is_custom_test_db):
                sb = SupabaseStorage(settings.supabase.url, settings.supabase.key)
                ok_sb, msg_sb = sb.check_connection()
                if ok_sb:
                    self.storage = sb
                    self.storage_backend = "supabase"
                    self.storage_status = "Supabase connecté"
                else:
                    self.storage = AlertStorage(settings.alerts_db_path)
                    self.storage_backend = "sqlite_fallback"
                    self.storage_status = f"SQLite (repli - {msg_sb})"
            else:
                self.storage = AlertStorage(settings.alerts_db_path)
        self.email_notifier = email_notifier or EmailNotifier(settings.smtp)
        self.sms_notifier = sms_notifier or SmsNotifier(settings.sms)
        if dedup_window_seconds is None:
            saved_dedup = self.storage.get_setting("dedup_window_seconds")
            self.dedup_window_seconds = (
                int(saved_dedup) if saved_dedup is not None else settings.dedup_window_seconds
            )
        else:
            self.dedup_window_seconds = int(dedup_window_seconds)
        self.email_min_severity = email_min_severity or settings.email_min_severity
        self.sms_min_severity = sms_min_severity or settings.sms_min_severity
        self.email_max_per_session = (
            settings.email_max_per_session
            if email_max_per_session is None
            else int(email_max_per_session)
        )
        self.sms_max_per_session = (
            settings.sms_max_per_session
            if sms_max_per_session is None
            else int(sms_max_per_session)
        )
        self._email_sent_count = 0
        self._sms_sent_count = 0

    def set_dedup_window_seconds(self, seconds: int) -> int:
        """Met à jour de façon bornée et sécurisée la fenêtre de déduplication (0-86400 s)."""
        val = int(seconds)
        if val < 0 or val > 86400:
            raise ValueError("La fenêtre de déduplication doit être comprise entre 0 et 86400 secondes.")
        self.dedup_window_seconds = val
        self.storage.set_setting("dedup_window_seconds", str(val))
        return val

    def _load_stored_email_recipients(self) -> tuple[str, ...] | None:
        raw = self.storage.get_setting(SETTING_EMAIL_RECIPIENTS)
        if raw is None:
            return None
        try:
            data = json.loads(raw)
        except Exception:
            return None
        if not isinstance(data, list):
            return None
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in data:
            if not isinstance(item, str):
                continue
            try:
                addr = validate_email_address(item)
            except ValueError:
                continue
            if addr.lower() not in seen:
                seen.add(addr.lower())
                cleaned.append(addr)
        return tuple(cleaned)

    def get_email_recipients(self) -> tuple[str, ...]:
        """Retourne les destinataires e-mail actifs (SQLite si définis, sinon .env)."""
        stored = self._load_stored_email_recipients()
        if stored is not None:
            return stored
        return tuple(getattr(self.email_notifier, "config", CyberGuardSettings.from_env().smtp).recipients)

    def set_email_recipients(self, recipients: list[str] | tuple[str, ...]) -> tuple[str, ...]:
        """Enregistre une liste validée de destinataires e-mail dans SQLite."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in recipients:
            addr = validate_email_address(raw)
            if addr.lower() not in seen:
                seen.add(addr.lower())
                cleaned.append(addr)
        if len(cleaned) > MAX_EMAIL_RECIPIENTS:
            raise ValueError(f"Nombre maximal de destinataires dépassé ({MAX_EMAIL_RECIPIENTS}).")
        self.storage.set_setting(SETTING_EMAIL_RECIPIENTS, json.dumps(cleaned))
        return tuple(cleaned)

    def add_email_recipient(self, email: str) -> tuple[str, ...]:
        """Valide et ajoute un destinataire e-mail aux alertes CyberGuard."""
        addr = validate_email_address(email)
        current = list(self.get_email_recipients())
        if any(r.lower() == addr.lower() for r in current):
            raise ValueError("Cette adresse e-mail est déjà inscrite aux notifications.")
        current.append(addr)
        return self.set_email_recipients(current)

    def remove_email_recipient(self, email: str) -> tuple[str, ...]:
        """Retire un destinataire e-mail de la liste persistée dans SQLite."""
        target = (email or "").strip().lower()
        current = [r for r in self.get_email_recipients() if r.lower() != target]
        return self.set_email_recipients(current)

    def reset_email_recipients_to_env(self) -> tuple[str, ...]:
        """Réinitialise la liste des destinataires d'après ALERT_EMAIL_TO (.env)."""
        env_recips = CyberGuardSettings.from_env().smtp.recipients
        return self.set_email_recipients(list(env_recips))

    def reload_env_config(self) -> CyberGuardSettings:
        """Recharge .env et actualise les notificateurs et seuils en mémoire."""
        cur = reload_env_settings()
        self.email_notifier = EmailNotifier(cur.smtp)
        self.sms_notifier = SmsNotifier(cur.sms)
        self.email_min_severity = cur.email_min_severity
        self.sms_min_severity = cur.sms_min_severity
        self.email_max_per_session = cur.email_max_per_session
        self.sms_max_per_session = cur.sms_max_per_session
        return cur

    def _get_active_email_notifier(self) -> EmailNotifier:
        stored = self._load_stored_email_recipients()
        if stored is not None and type(self.email_notifier) is EmailNotifier:
            cfg = replace(self.email_notifier.config, recipients=stored)
            return EmailNotifier(cfg)
        return self.email_notifier

    def send_test_email(self, recipient: str | None = None) -> list[NotificationResult]:
        """Envoie un e-mail de test vers les destinataires actifs (ou une adresse cible)."""
        cur_smtp = CyberGuardSettings.from_env().smtp
        if recipient is not None:
            target = (validate_email_address(recipient),)
        else:
            target = self.get_email_recipients() or cur_smtp.recipients
        cfg = replace(cur_smtp, recipients=target)
        test_alert = AlertRecord(
            origin="simulation",
            attack_type="Test Notification SMTP",
            severity="INFO",
            confidence=1.0,
            description="Message de test envoyé depuis l'interface CyberGuard.",
            src_ip="127.0.0.1",
        )
        res_list = EmailNotifier(cfg).send(test_alert)
        for r in res_list:
            self.storage.record_notification(
                test_alert.alert_id, utc_now_iso(), r.channel, r.recipient_masked, r.status, r.detail
            )
        return res_list

    def record_analysis_run(
        self,
        *,
        origin: str,
        source_name: str,
        events_count: int,
        detections_count: int,
        engine_used: str,
    ) -> None:
        self.storage.record_analysis_run(
            timestamp=utc_now_iso(),
            origin=origin,
            source_name=source_name,
            events_count=events_count,
            detections_count=detections_count,
            engine_used=engine_used,
        )

    def list_analysis_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.storage.list_analysis_runs(limit=limit)

    def process_detection(
        self,
        *,
        origin: str,
        attack_type: str,
        confidence: float,
        description: str,
        src_ip: str | None = None,
        dst_ip: str | None = None,
        dst_port: int | None = None,
        endpoint: str | None = None,
        rule_id: str | None = None,
        status_hint: str = "alerte",
        evidence: dict[str, Any] | None = None,
        mitre: MitreMapping | None = None,
        notify: bool = True,
    ) -> dict[str, Any]:
        """Enregistre une détection, applique MITRE + déduplication et notifie si requis."""
        ev = dict(evidence or {})
        ev.setdefault("confidence", confidence)
        if rule_id:
            ev.setdefault("rule_id", rule_id)
        if dst_port is not None:
            ev.setdefault("dst_port", dst_port)

        mitre_res = mitre or map_detection_to_mitre(attack_type, origin, ev)
        severity = classify_severity(attack_type, confidence, status=status_hint)

        alert = AlertRecord(
            origin=origin,
            attack_type=attack_type,
            severity=severity,
            confidence=confidence,
            description=description,
            src_ip=src_ip,
            dst_ip=dst_ip,
            dst_port=dst_port,
            endpoint=endpoint,
            rule_id=rule_id,
            mitre_tactic_id=mitre_res.tactic_id,
            mitre_tactic_name=mitre_res.tactic_name,
            mitre_technique_id=mitre_res.technique_id,
            mitre_technique_name=mitre_res.technique_name,
            mitre_justification=mitre_res.justification,
            evidence=ev,
        )

        recent = self.storage.find_recent_by_fingerprint(
            alert.fingerprint, self.dedup_window_seconds, alert.timestamp
        )
        if recent is not None:
            new_count = self.storage.increment_occurrence(recent["alert_id"], alert.timestamp)
            self.storage.record_notification(
                alert_id=recent["alert_id"],
                timestamp=utc_now_iso(),
                channel="ALL",
                recipient_masked="-",
                status="SKIPPED_DEDUP",
                detail=f"Incident déjà actif (occurrences={new_count}, fenêtre={self.dedup_window_seconds}s)",
            )
            return {
                "alert_id": recent["alert_id"],
                "deduplicated": True,
                "occurrence_count": new_count,
                "severity": recent["severity"],
                "notifications": [],
            }

        self.storage.insert_alert(alert)
        notif_events: list[dict[str, str]] = []

        if notify and SEVERITY_ORDER[severity] >= SEVERITY_ORDER[self.email_min_severity]:
            if self.email_max_per_session > 0 and self._email_sent_count >= self.email_max_per_session:
                detail = f"Plafond E-mail par session atteint ({self.email_max_per_session})"
                self.storage.record_notification(
                    alert.alert_id, utc_now_iso(), "EMAIL", "-", "SKIPPED_QUOTA", detail
                )
                notif_events.append({"channel": "EMAIL", "status": "SKIPPED_QUOTA", "detail": detail})
            else:
                for res in self._get_active_email_notifier().send(alert):
                    if res.status == "SENT":
                        self._email_sent_count += 1
                    self.storage.record_notification(
                        alert.alert_id, utc_now_iso(), res.channel, res.recipient_masked, res.status, res.detail
                    )
                    notif_events.append({"channel": res.channel, "status": res.status, "detail": res.detail})

        if notify and SEVERITY_ORDER[severity] >= SEVERITY_ORDER[self.sms_min_severity]:
            if self.sms_max_per_session > 0 and self._sms_sent_count >= self.sms_max_per_session:
                detail = f"Plafond SMS par session atteint ({self.sms_max_per_session})"
                self.storage.record_notification(
                    alert.alert_id, utc_now_iso(), "SMS", "-", "SKIPPED_QUOTA", detail
                )
                notif_events.append({"channel": "SMS", "status": "SKIPPED_QUOTA", "detail": detail})
            else:
                for res in self.sms_notifier.send(alert):
                    if res.status == "SENT":
                        self._sms_sent_count += 1
                    self.storage.record_notification(
                        alert.alert_id, utc_now_iso(), res.channel, res.recipient_masked, res.status, res.detail
                    )
                    notif_events.append({"channel": res.channel, "status": res.status, "detail": res.detail})

        return {
            "alert_id": alert.alert_id,
            "deduplicated": False,
            "occurrence_count": 1,
            "severity": severity,
            "mitre": mitre_res.to_dict(),
            "notifications": notif_events,
        }

    def list_alerts(
        self,
        limit: int = 200,
        origin: str | None = None,
        severity: str | None = None,
    ) -> list[dict[str, Any]]:
        return self.storage.list_alerts(limit=limit, origin=origin, severity=severity)

    def list_notifications(self, limit: int = 200) -> list[dict[str, Any]]:
        return self.storage.list_notifications(limit=limit)

    def update_alert_status(self, alert_id: str, new_status: str) -> bool:
        return self.storage.update_status(alert_id, new_status)

    def get_stats(self) -> dict[str, Any]:
        return self.storage.get_stats()
