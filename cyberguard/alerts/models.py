"""Modèles de données et classification de gravité pour les alertes CyberGuard."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

VALID_ORIGINS: tuple[str, ...] = (
    "surveillance_reseau",
    "surveillance_web",
    "dataset",
    "simulation",
)

SEVERITY_ORDER: dict[str, int] = {
    "INFO": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


def utc_now_iso() -> str:
    """Retourne l'horodatage UTC ISO-8601."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def classify_severity(
    attack_type: str,
    confidence: float,
    status: str = "alerte",
) -> str:
    """Classifie la gravité (CRITICAL, HIGH, MEDIUM, LOW, INFO) selon menace et confiance."""
    norm = attack_type.strip().lower()
    if norm in ("benin", "benign", "normal"):
        return "INFO"
    if status == "suspect_non_confirme":
        return "LOW"

    critical_types = ("ddos", "dos hulk", "sql injection", "sqli", "exploits", "bot")
    high_types = (
        "dos",
        "dos goldeneye",
        "dos lent",
        "xss",
        "directory traversal",
        "path traversal",
        "ftp-patator",
        "ssh-patator",
        "brute force",
        "brute force http",
        "brute force reseau",
    )
    medium_types = ("portscan", "scan de ports", "reconnaissance", "fuzzers", "analysis")

    if any(k in norm for k in critical_types):
        return "CRITICAL" if confidence >= 0.80 else "HIGH"
    if any(k in norm for k in high_types):
        return "CRITICAL" if confidence >= 0.92 else ("HIGH" if confidence >= 0.65 else "MEDIUM")
    if any(k in norm for k in medium_types):
        return "HIGH" if confidence >= 0.88 else "MEDIUM"
    return "MEDIUM" if confidence >= 0.70 else "LOW"


def build_fingerprint(
    origin: str,
    attack_type: str,
    src_ip: str | None,
    target: str | int | None,
) -> str:
    """Calcule une empreinte stable d'incident pour déduplication des alertes."""
    raw = f"{origin.lower()}|{attack_type.lower()}|{src_ip or 'unknown'}|{target if target is not None else 'any'}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass
class AlertRecord:
    """Représentation complète d'une alerte CyberGuard."""

    origin: str
    attack_type: str
    severity: str
    confidence: float
    description: str
    src_ip: str | None = None
    dst_ip: str | None = None
    dst_port: int | None = None
    endpoint: str | None = None
    rule_id: str | None = None
    mitre_tactic_id: str | None = None
    mitre_tactic_name: str | None = None
    mitre_technique_id: str | None = None
    mitre_technique_name: str | None = None
    mitre_justification: str | None = None
    status: str = "nouvelle"
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    timestamp: str = field(default_factory=utc_now_iso)
    last_seen: str = ""
    occurrence_count: int = 1
    fingerprint: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.origin not in VALID_ORIGINS:
            raise ValueError(f"Origine invalide '{self.origin}'. Attendu : {VALID_ORIGINS}")
        if self.severity not in SEVERITY_ORDER:
            raise ValueError(f"Gravité invalide '{self.severity}'.")
        if not self.last_seen:
            self.last_seen = self.timestamp
        if not self.fingerprint:
            target = self.endpoint if self.endpoint else self.dst_port
            self.fingerprint = build_fingerprint(self.origin, self.attack_type, self.src_ip, target)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "timestamp": self.timestamp,
            "last_seen": self.last_seen,
            "origin": self.origin,
            "attack_type": self.attack_type,
            "severity": self.severity,
            "confidence": round(float(self.confidence), 4),
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "dst_port": self.dst_port,
            "endpoint": self.endpoint,
            "rule_id": self.rule_id,
            "description": self.description,
            "mitre_tactic_id": self.mitre_tactic_id,
            "mitre_tactic_name": self.mitre_tactic_name,
            "mitre_technique_id": self.mitre_technique_id,
            "mitre_technique_name": self.mitre_technique_name,
            "mitre_justification": self.mitre_justification,
            "status": self.status,
            "occurrence_count": self.occurrence_count,
            "fingerprint": self.fingerprint,
            "evidence": self.evidence,
        }
