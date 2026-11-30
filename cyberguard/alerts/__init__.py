"""Module de gestion des alertes, gravité, déduplication et notifications SMTP/SMS."""

from .manager import AlertManager, validate_email_address
from .models import SEVERITY_ORDER, VALID_ORIGINS, AlertRecord, build_fingerprint, classify_severity
from .notifiers import EmailNotifier, NotificationResult, SmsNotifier, mask_recipient
from .storage import AlertStorage
from .supabase_storage import SupabaseStorage

__all__ = [
    "VALID_ORIGINS",
    "SEVERITY_ORDER",
    "AlertRecord",
    "classify_severity",
    "build_fingerprint",
    "AlertStorage",
    "SupabaseStorage",
    "EmailNotifier",
    "SmsNotifier",
    "NotificationResult",
    "mask_recipient",
    "AlertManager",
    "validate_email_address",
]
