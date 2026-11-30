"""Configuration sécurisée chargée depuis l'environnement (conforme ISO 27001)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _as_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class SmtpConfig:
    """Paramètres SMTP lus exclusivement depuis les variables d'environnement."""

    host: str
    port: int
    user: str
    password: str
    use_tls: bool
    sender: str
    recipients: tuple[str, ...]
    sender_name: str = "CyberGuard"

    @property
    def is_configured(self) -> bool:
        return bool(self.host and self.sender and self.recipients)

    @classmethod
    def from_env(cls) -> "SmtpConfig":
        load_dotenv(override=False)
        raw_to = os.getenv("ALERT_EMAIL_TO", "")
        recips = tuple(r.strip() for r in raw_to.split(",") if r.strip())
        return cls(
            host=os.getenv("SMTP_HOST", "").strip(),
            port=int(os.getenv("SMTP_PORT", "587")),
            user=os.getenv("SMTP_USER", "").strip(),
            password=os.getenv("SMTP_PASSWORD", ""),
            use_tls=_as_bool(os.getenv("SMTP_USE_TLS"), default=True),
            sender=os.getenv("SMTP_FROM", "").strip(),
            recipients=recips,
            sender_name=os.getenv("SMTP_SENDER_NAME", "CyberGuard").strip() or "CyberGuard",
        )


@dataclass(frozen=True)
class SmsConfig:
    """Paramètres de la passerelle API SMS lus depuis l'environnement."""

    api_url: str
    api_key: str
    sender: str
    recipients: tuple[str, ...]
    provider: str = "generic_json"
    account_sid: str = ""
    timeout_s: float = 10.0

    @property
    def is_configured(self) -> bool:
        return bool(self.api_url and self.recipients)

    @classmethod
    def from_env(cls) -> "SmsConfig":
        load_dotenv(override=False)
        raw_to = os.getenv("ALERT_SMS_TO", "")
        recips = tuple(r.strip() for r in raw_to.split(",") if r.strip())
        provider = os.getenv("SMS_PROVIDER", "generic_json").strip().lower() or "generic_json"
        api_url = os.getenv("SMS_API_URL", "").strip()
        if not api_url and provider == "brevo":
            api_url = "https://api.brevo.com/v3/transactionalSMS/send"
        return cls(
            api_url=api_url,
            api_key=os.getenv("SMS_API_KEY", ""),
            sender=os.getenv("SMS_SENDER", "CyberGuard").strip(),
            recipients=recips,
            provider=provider,
            account_sid=os.getenv("SMS_ACCOUNT_SID", "").strip(),
        )


@dataclass(frozen=True)
class SupabaseConfig:
    """Paramètres de connexion Supabase REST (PostgREST) lus depuis l'environnement."""

    url: str
    key: str

    @property
    def is_configured(self) -> bool:
        return bool(self.url and self.key)

    @classmethod
    def from_env(cls) -> "SupabaseConfig":
        load_dotenv(override=False)
        return cls(
            url=os.getenv("SUPABASE_URL", "").strip().rstrip("/"),
            key=os.getenv("SUPABASE_KEY", "").strip(),
        )


@dataclass(frozen=True)
class CyberGuardSettings:
    """Configuration globale de la plateforme."""

    alerts_db_path: str
    dedup_window_seconds: int
    email_min_severity: str
    sms_min_severity: str
    email_max_per_session: int
    sms_max_per_session: int
    smtp: SmtpConfig
    sms: SmsConfig
    supabase: SupabaseConfig = SupabaseConfig("", "")

    @classmethod
    def from_env(cls) -> "CyberGuardSettings":
        load_dotenv(override=False)
        return cls(
            alerts_db_path=os.getenv("CYBERGUARD_ALERTS_DB", "data/cyberguard_alerts.db"),
            dedup_window_seconds=int(os.getenv("CYBERGUARD_DEDUP_SECONDS", "300")),
            email_min_severity=os.getenv("EMAIL_MIN_SEVERITY", "MEDIUM").strip().upper() or "MEDIUM",
            sms_min_severity=os.getenv("SMS_MIN_SEVERITY", "CRITICAL").strip().upper() or "CRITICAL",
            email_max_per_session=int(os.getenv("EMAIL_MAX_PER_SESSION", "0")),
            sms_max_per_session=int(os.getenv("SMS_MAX_PER_SESSION", "1")),
            smtp=SmtpConfig.from_env(),
            sms=SmsConfig.from_env(),
            supabase=SupabaseConfig.from_env(),
        )


def reload_env_settings() -> CyberGuardSettings:
    """Recharge explicitement .env depuis le disque (ex. bouton Recharger dans Streamlit)."""
    load_dotenv(override=True)
    return CyberGuardSettings.from_env()
