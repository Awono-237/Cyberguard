"""Référentiel MITRE ATT&CK et attribution justifiée des tactiques et techniques."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MitreMapping:
    """Résultat d'association MITRE ATT&CK pour une détection CyberGuard."""

    mapped: bool
    tactic_id: str | None
    tactic_name: str | None
    technique_id: str | None
    technique_name: str | None
    description: str
    justification: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mapped": self.mapped,
            "tactic_id": self.tactic_id,
            "tactic_name": self.tactic_name,
            "technique_id": self.technique_id,
            "technique_name": self.technique_name,
            "description": self.description,
            "justification": self.justification,
        }


# Catalogue validé des tactiques et techniques pertinentes pour CyberGuard
MITRE_CATALOG: dict[str, dict[str, str]] = {
    "T1046": {
        "tactic_id": "TA0007",
        "tactic_name": "Discovery",
        "technique_id": "T1046",
        "technique_name": "Network Service Discovery",
        "description": "Énumération des ports ou services réseau ouverts sur des hôtes cibles.",
    },
    "T1110": {
        "tactic_id": "TA0006",
        "tactic_name": "Credential Access",
        "technique_id": "T1110",
        "technique_name": "Brute Force",
        "description": "Tentatives répétées d'authentification pour deviner des identifiants valides.",
    },
    "T1110.001": {
        "tactic_id": "TA0006",
        "tactic_name": "Credential Access",
        "technique_id": "T1110.001",
        "technique_name": "Brute Force: Password Guessing",
        "description": "Essais systématiques de mots de passe sur un service d'authentification (SSH, FTP, HTTP).",
    },
    "T1498": {
        "tactic_id": "TA0040",
        "tactic_name": "Impact",
        "technique_id": "T1498",
        "technique_name": "Network Denial of Service",
        "description": "Saturation de la bande passante ou des files réseau par un volume excessif de paquets/flux.",
    },
    "T1499": {
        "tactic_id": "TA0040",
        "tactic_name": "Impact",
        "technique_id": "T1499",
        "technique_name": "Endpoint Denial of Service",
        "description": "Épuisement des ressources applicatives ou des connexions (ex. DoS lent HTTP/GoldenEye).",
    },
    "T1071": {
        "tactic_id": "TA0011",
        "tactic_name": "Command and Control",
        "technique_id": "T1071",
        "technique_name": "Application Layer Protocol",
        "description": "Communication C2 dissimulée dans un protocole applicatif standard (HTTP, DNS, etc.).",
    },
    "T1190": {
        "tactic_id": "TA0001",
        "tactic_name": "Initial Access",
        "technique_id": "T1190",
        "technique_name": "Exploit Public-Facing Application",
        "description": "Exploitation d'une application exposée (ex. injection SQL ou faille applicative web).",
    },
    "T1059.007": {
        "tactic_id": "TA0002",
        "tactic_name": "Execution",
        "technique_id": "T1059.007",
        "technique_name": "Command and Scripting Interpreter: JavaScript",
        "description": "Injection et exécution de code JavaScript malveillant côté client (XSS).",
    },
    "T1083": {
        "tactic_id": "TA0007",
        "tactic_name": "Discovery",
        "technique_id": "T1083",
        "technique_name": "File and Directory Discovery",
        "description": "Énumération ou traversée de répertoires (Directory Traversal) pour accéder aux fichiers système.",
    },
    "T1595.002": {
        "tactic_id": "TA0043",
        "tactic_name": "Reconnaissance",
        "technique_id": "T1595.002",
        "technique_name": "Active Scanning: Vulnerability Scanning",
        "description": "Balayage actif d'une application web (scanners automatisés, énumération de chemins).",
    },
}


def _unmapped(reason: str) -> MitreMapping:
    return MitreMapping(
        mapped=False,
        tactic_id=None,
        tactic_name=None,
        technique_id=None,
        technique_name=None,
        description="Aucune technique MITRE ATT&CK attribuée.",
        justification=reason,
    )


def _build_mapping(tech_id: str, justification: str) -> MitreMapping:
    entry = MITRE_CATALOG[tech_id]
    return MitreMapping(
        mapped=True,
        tactic_id=entry["tactic_id"],
        tactic_name=entry["tactic_name"],
        technique_id=entry["technique_id"],
        technique_name=entry["technique_name"],
        description=entry["description"],
        justification=justification,
    )


def map_detection_to_mitre(
    attack_type: str,
    origin: str,
    evidence: dict[str, Any] | None = None,
) -> MitreMapping:
    """Associe une détection à une technique MITRE ATT&CK uniquement si les preuves sont suffisantes."""
    ev = evidence or {}
    norm = attack_type.strip().lower()
    conf = float(ev.get("confidence", 0.0))
    rule_id = str(ev.get("rule_id", ""))
    patterns = ev.get("matched_patterns") or []

    # Jamais de mapping MITRE spéculatif sur trafic bénin ou anomalies génériques sans signature précise
    if norm in ("benin", "benign", "normal"):
        return _unmapped("Événement classé bénin.")
    if norm in ("anomalie reseau", "anomalie réseau", "suspect_non_confirme", "comportement http suspect"):
        if norm == "comportement http suspect" and ev.get("scanner_agent"):
            return _build_mapping(
                "T1595.002",
                f"User-Agent de scanner actif détecté ({ev['scanner_agent']}) sur {origin}.",
            )
        if norm == "comportement http suspect" and int(ev.get("not_found_count", 0)) >= 10:
            return _build_mapping(
                "T1595.002",
                f"Rafale d'erreurs 404 ({ev['not_found_count']} requêtes) caractéristique d'un scan de répertoires.",
            )
        return _unmapped(
            f"Preuves techniques insuffisantes pour attribuer une technique MITRE précise à '{attack_type}'."
        )

    # 1. Reconnaissance / Scan de ports
    if norm in ("portscan", "scan de ports", "reconnaissance"):
        distinct_ports = int(ev.get("distinct_ports", 0))
        if distinct_ports >= 6 or rule_id in ("R1", "R9") or conf >= 0.70:
            return _build_mapping(
                "T1046",
                f"Sonde multi-ports détectée (ports distincts={distinct_ports}, règle={rule_id or 'N/A'}, confiance={conf:.2f}).",
            )
        return _unmapped("Nombre de ports distincts et confiance insuffisants pour confirmer T1046.")

    # 2. Brute Force (réseau FTP/SSH ou HTTP)
    if norm in ("ftp-patator", "ssh-patator", "brute force", "brute force reseau", "brute force http"):
        attempts = int(ev.get("attempts", ev.get("flow_count", 0)))
        dst_port = ev.get("dst_port")
        if attempts >= 5 or rule_id in ("R4", "R5") or dst_port in (21, 22, 23, 3389, 445) or conf >= 0.70:
            tech = "T1110.001" if (attempts >= 5 or norm in ("ftp-patator", "ssh-patator", "brute force http")) else "T1110"
            return _build_mapping(
                tech,
                f"Tentatives répétées d'authentification observées (essais={attempts}, port={dst_port}, règle={rule_id or 'N/A'}).",
            )
        return _unmapped("Preuves insuffisantes pour confirmer une attaque par force brute (T1110).")

    # 3. DoS / DDoS
    if norm in ("ddos", "dos", "dos hulk", "dos/ddos"):
        pps = float(ev.get("packets_per_sec", 0.0))
        bps = float(ev.get("bytes_per_sec", 0.0))
        if pps >= 500 or bps >= 1e5 or rule_id in ("R2", "R7", "R10") or conf >= 0.70:
            return _build_mapping(
                "T1498",
                f"Trafic volumétrique compatible DoS/DDoS (pps={pps:.1f}, bps={bps:.1f}, règle={rule_id or 'N/A'}, confiance={conf:.2f}).",
            )
        return _unmapped("Métriques volumétriques et confiance insuffisantes pour confirmer T1498.")

    if norm in ("dos goldeneye", "dos lent"):
        if rule_id in ("R3", "R8") or conf >= 0.70 or float(ev.get("duration", 0.0)) > 0:
            return _build_mapping(
                "T1499",
                f"Comportement d'épuisement applicatif/connexions lentes (règle={rule_id or 'N/A'}, confiance={conf:.2f}).",
            )
        return _unmapped("Preuves insuffisantes pour confirmer T1499.")

    # 4. Bot / C2
    if norm == "bot":
        if rule_id == "R6" or conf >= 0.75:
            return _build_mapping(
                "T1071",
                f"Signature comportementale Bot/C2 sur protocole applicatif (règle={rule_id or 'N/A'}, confiance={conf:.2f}).",
            )
        return _unmapped("Confiance insuffisante pour attribuer T1071 (C2).")

    # 5. Attaques Web & Exploits
    if norm in ("sql injection", "sqli", "exploits"):
        if patterns or rule_id == "R11" or conf >= 0.70:
            return _build_mapping(
                "T1190",
                f"Motif d'exploitation/injection détecté ({', '.join(patterns[:3]) or rule_id or f'conf={conf:.2f}'}).",
            )
        return _unmapped("Aucun motif d'injection/exploit validé pour attribuer T1190.")

    if norm in ("xss", "cross-site scripting"):
        if patterns or conf >= 0.70:
            return _build_mapping(
                "T1059.007",
                f"Charge utile JavaScript/HTML suspecte détectée ({', '.join(patterns[:3])}).",
            )
        return _unmapped("Aucun vecteur XSS caractérisé pour attribuer T1059.007.")

    if norm in ("directory traversal", "path traversal"):
        if patterns or conf >= 0.70:
            return _build_mapping(
                "T1083",
                f"Tentative de traversée d'arborescence détectée ({', '.join(patterns[:3])}).",
            )
        return _unmapped("Aucun motif de traversée de répertoires caractérisé pour T1083.")

    return _unmapped(f"Type d'événement '{attack_type}' sans règle de correspondance MITRE validée.")


def summarize_mitre_mappings(mappings: list[MitreMapping]) -> list[dict[str, Any]]:
    """Agrège les techniques MITRE ATT&CK observées par fréquence."""
    counts: dict[str, dict[str, Any]] = {}
    for m in mappings:
        if not m.mapped or not m.technique_id:
            continue
        if m.technique_id not in counts:
            counts[m.technique_id] = {
                "tactic_id": m.tactic_id,
                "tactic_name": m.tactic_name,
                "technique_id": m.technique_id,
                "technique_name": m.technique_name,
                "count": 0,
            }
        counts[m.technique_id]["count"] += 1
    return sorted(counts.values(), key=lambda x: -x["count"])
