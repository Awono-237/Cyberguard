"""Configuration sécurisée chargée depuis l'environnement (conforme ISO 27001)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _as_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _get_config_value(key: str, default: str = "", section: str | None = None) -> str:
    """Lit d'abord os.getenv (prioritaire) puis streamlit.secrets si disponible."""
    env_val = os.getenv(key)
    if env_val is not None and env_val != "":
        return env_val
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return default
        if key in secrets:
            val = secrets[key]
            return "" if val is None else str(val)
        if section and section in secrets:
            sub = secrets[section]
            short_key = key.split("_", 1)[1].lower() if "_" in key else key.lower()
            for candidate in (key, key.lower(), short_key):
                if candidate in sub and sub[candidate] is not None:
                    return str(sub[candidate])
    except Exception:
        pass
    return default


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
        raw_to = _get_config_value("ALERT_EMAIL_TO", "", section="smtp")
        recips = tuple(r.strip() for r in raw_to.split(",") if r.strip())
        return cls(
            host=_get_config_value("SMTP_HOST", "", section="smtp").strip(),
            port=int(_get_config_value("SMTP_PORT", "587", section="smtp") or "587"),
            user=_get_config_value("SMTP_USER", "", section="smtp").strip(),
            password=_get_config_value("SMTP_PASSWORD", "", section="smtp"),
            use_tls=_as_bool(_get_config_value("SMTP_USE_TLS", "true", section="smtp"), default=True),
            sender=_get_config_value("SMTP_FROM", "", section="smtp").strip(),
            recipients=recips,
            sender_name=_get_config_value("SMTP_SENDER_NAME", "CyberGuard", section="smtp").strip() or "CyberGuard",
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
        raw_to = _get_config_value("ALERT_SMS_TO", "", section="sms")
        recips = tuple(r.strip() for r in raw_to.split(",") if r.strip())
        provider = _get_config_value("SMS_PROVIDER", "generic_json", section="sms").strip().lower() or "generic_json"
        api_url = _get_config_value("SMS_API_URL", "", section="sms").strip()
        if not api_url and provider == "brevo":
            api_url = "https://api.brevo.com/v3/transactionalSMS/send"
        return cls(
            api_url=api_url,
            api_key=_get_config_value("SMS_API_KEY", "", section="sms"),
            sender=_get_config_value("SMS_SENDER", "CyberGuard", section="sms").strip(),
            recipients=recips,
            provider=provider,
            account_sid=_get_config_value("SMS_ACCOUNT_SID", "", section="sms").strip(),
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
            url=_get_config_value("SUPABASE_URL", "", section="supabase").strip().rstrip("/"),
            key=_get_config_value("SUPABASE_KEY", "", section="supabase").strip(),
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
            alerts_db_path=_get_config_value("CYBERGUARD_ALERTS_DB", "data/cyberguard_alerts.db"),
            dedup_window_seconds=int(_get_config_value("CYBERGUARD_DEDUP_SECONDS", "300") or "300"),
            email_min_severity=_get_config_value("EMAIL_MIN_SEVERITY", "MEDIUM").strip().upper() or "MEDIUM",
            sms_min_severity=_get_config_value("SMS_MIN_SEVERITY", "CRITICAL").strip().upper() or "CRITICAL",
            email_max_per_session=int(_get_config_value("EMAIL_MAX_PER_SESSION", "0") or "0"),
            sms_max_per_session=int(_get_config_value("SMS_MAX_PER_SESSION", "1") or "1"),
            smtp=SmtpConfig.from_env(),
            sms=SmsConfig.from_env(),
            supabase=SupabaseConfig.from_env(),
        )


def reload_env_settings() -> CyberGuardSettings:
    """Recharge explicitement .env depuis le disque (ex. bouton Recharger dans Streamlit)."""
    load_dotenv(override=True)
    return CyberGuardSettings.from_env()
