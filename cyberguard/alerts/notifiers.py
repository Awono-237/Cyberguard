"""Envoi de notifications par e-mail (SMTP) et SMS (API HTTP)."""

from __future__ import annotations

import html
import json
import re
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formataddr, parseaddr
from typing import Any

import requests

from config.settings import SmsConfig, SmtpConfig
from .models import AlertRecord

ORIGIN_LABELS: dict[str, str] = {
    "surveillance_reseau": "Surveillance réseau",
    "surveillance_web": "Surveillance web (HTTP)",
    "dataset": "Analyse de jeu de données",
    "simulation": "Laboratoire de simulation isolé",
}

SEVERITY_COLORS: dict[str, tuple[str, str]] = {
    "CRITICAL": ("#991B1B", "#FEE2E2"),
    "HIGH": ("#9A3412", "#FFEDD5"),
    "MEDIUM": ("#92400E", "#FEF3C7"),
    "LOW": ("#1E40AF", "#DBEAFE"),
    "INFO": ("#334155", "#F1F5F9"),
}

EVIDENCE_LABELS: dict[str, str] = {
    "matched_patterns": "Motifs détectés",
    "rule_id": "Règle déclenchée",
    "confidence": "Indice de confiance",
    "dst_port": "Port ciblé",
    "packets_per_sec": "Débit (paquets/s)",
    "bytes_per_sec": "Débit (octets/s)",
    "syn_ratio": "Ratio paquets SYN",
    "unique_dst_ports": "Ports distincts sondés",
    "failed_logins": "Échecs d'authentification",
    "request_count": "Nombre de requêtes",
    "sample_uri": "URI / Requête observée",
    "method": "Méthode HTTP",
    "status_code": "Code HTTP",
    "user_agent": "User-Agent",
}


def mask_recipient(value: str) -> str:
    """Masque partiellement un e-mail ou numéro pour la journalisation ISO 27001."""
    val = value.strip()
    if "@" in val:
        local, dom = val.split("@", 1)
        head = local[:2] if len(local) >= 2 else local[:1]
        return f"{head}***@{dom}"
    if len(val) > 4:
        return f"***{val[-4:]}"
    return "***"


@dataclass(frozen=True)
class NotificationResult:
    channel: str
    recipient_masked: str
    status: str
    detail: str


class EmailNotifier:
    """Client SMTP stdlib (smtplib) envoyant des rapports d'alerte texte et HTML."""

    def __init__(self, config: SmtpConfig) -> None:
        self.config = config

    @staticmethod
    def _origin_label(origin: str) -> str:
        return ORIGIN_LABELS.get(origin, origin)

    @staticmethod
    def _format_target(alert: AlertRecord) -> str:
        host_part = alert.dst_ip or "Hôte local / non précisé"
        port_part = f":{alert.dst_port}" if alert.dst_port is not None else ""
        ep_part = f" — Endpoint `{alert.endpoint}`" if alert.endpoint else ""
        return f"{host_part}{port_part}{ep_part}"

    @staticmethod
    def _format_evidence_items(evidence: dict[str, Any]) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        for k, v in (evidence or {}).items():
            if v is None or v == "" or v == []:
                continue
            label = EVIDENCE_LABELS.get(k, str(k))
            if isinstance(v, float):
                val_str = f"{v:.4g}"
            elif isinstance(v, (list, tuple)):
                val_str = ", ".join(str(x) for x in v[:10])
                if len(v) > 10:
                    val_str += f" (+{len(v) - 10})"
            elif isinstance(v, dict):
                val_str = json.dumps(v, ensure_ascii=False, default=str)
            else:
                val_str = str(v)
            if len(val_str) > 240:
                val_str = val_str[:237] + "..."
            items.append((label, val_str))
        return items

    @staticmethod
    def _recommended_actions(alert: AlertRecord) -> list[str]:
        norm = alert.attack_type.strip().lower()
        if "test notification" in norm:
            return [
                "Aucune action requise : ce message confirme que le canal d'alerte e-mail CyberGuard est opérationnel.",
                "Vérifiez les destinataires autorisés dans l'interface CyberGuard (Paramètres ou Gestion des alertes).",
            ]
        if "sql" in norm or "sqli" in norm:
            return [
                "Auditer l'endpoint HTTP ciblé et vérifier l'utilisation stricte de requêtes SQL paramétrées.",
                "Inspecter les journaux applicatifs et bases de données autour de l'horodatage de l'alerte.",
                "Bloquer ou filtrer temporairement l'IP source si elle n'appartient pas à un test autorisé.",
            ]
        if "xss" in norm:
            return [
                "Vérifier l'échappement contextuel des paramètres utilisateur sur l'endpoint ciblé.",
                "Contrôler la politique Content-Security-Policy (CSP) et les règles WAF actives.",
            ]
        if "traversal" in norm:
            return [
                "Vérifier la normalisation des chemins de fichiers et les permissions d'accès sur le serveur web.",
                "Contrôler dans les journaux si des réponses HTTP 200 ont suivi les tentatives d'accès.",
            ]
        if "brute" in norm or "patator" in norm:
            return [
                "Analyser les échecs d'authentification associés à l'IP source et vérifier si un compte a été compromis.",
                "Appliquer une limitation de débit (rate-limiting) ou un blocage temporaire sur l'IP source.",
            ]
        if "portscan" in norm or "scan" in norm or "reconnaissance" in norm:
            return [
                "Vérifier que seuls les ports strictement nécessaires sont exposés sur le pare-feu.",
                "Corréler l'IP source avec d'éventuelles tentatives d'exploitation ultérieures.",
            ]
        if "dos" in norm or "ddos" in norm or "hulk" in norm or "goldeneye" in norm:
            return [
                "Activer une limitation de connexions / bande passante et surveiller la disponibilité du service ciblé.",
                "Analyser les flux entrants pour filtrer les sources ou signatures volumétriques.",
            ]
        if "bot" in norm:
            return [
                "Inspecter l'hôte source pour détecter d'éventuelles connexions sortantes récurrentes (C2).",
                "Isoler le poste si une activité malveillante persistante est confirmée.",
            ]
        return [
            "Ouvrir l'alerte dans CyberGuard (Gestion des alertes) pour examiner l'ensemble des preuves JSON.",
            "Qualifier l'incident (confirmé ou faux positif) et tracer la remédiation associée.",
        ]

    def _format_subject(self, alert: AlertRecord) -> str:
        origin_lbl = self._origin_label(alert.origin)
        if "test notification" in alert.attack_type.lower():
            return "[CyberGuard][INFO] Vérification du service de notification e-mail"
        src = alert.src_ip or "Source inconnue"
        return f"[CyberGuard][{alert.severity}] {alert.attack_type} | Source {src} ({origin_lbl})"

    def _format_body(self, alert: AlertRecord) -> str:
        origin_lbl = self._origin_label(alert.origin)
        mitre = (
            f"{alert.mitre_technique_id} — {alert.mitre_technique_name} "
            f"(Tactique : {alert.mitre_tactic_id or ''} {alert.mitre_tactic_name or ''})"
            if alert.mitre_technique_id
            else "Non attribuée (preuves techniques insuffisantes)"
        )
        ev_items = self._format_evidence_items(alert.evidence)
        ev_lines = "\n".join(f"  - {k} : {v}" for k, v in ev_items) if ev_items else "  - Aucune preuve complémentaire"
        actions = "\n".join(f"  {i}. {act}" for i, act in enumerate(self._recommended_actions(alert), 1))
        sim_note = (
            "Contexte       : TEST / SIMULATION ISOLÉE (environnement contrôlé)\n"
            if alert.origin == "simulation"
            else "Contexte       : SURVEILLANCE ACTIVE\n"
        )
        return (
            f"================================================================\n"
            f"CYBERGUARD — NOTIFICATION D'ALERTE DE SÉCURITÉ [{alert.severity}]\n"
            f"================================================================\n\n"
            f"1. RÉSUMÉ DE L'INCIDENT\n"
            f"-----------------------\n"
            f"Référence      : {alert.alert_id}\n"
            f"Horodatage UTC : {alert.timestamp}\n"
            f"{sim_note}"
            f"Origine        : {origin_lbl} ({alert.origin})\n"
            f"Menace         : {alert.attack_type}\n"
            f"Gravité        : {alert.severity}\n"
            f"Confiance      : {alert.confidence:.1%}\n"
            f"Statut         : {alert.status} (occurrences : {alert.occurrence_count})\n\n"
            f"2. VECTEUR & CIBLE\n"
            f"------------------\n"
            f"IP Source      : {alert.src_ip or 'Non renseignée'}\n"
            f"Cible          : {self._format_target(alert)}\n"
            f"Règle / Moteur : {alert.rule_id or 'Détection comportementale / IA hybride'}\n\n"
            f"3. ANALYSE & ATTRIBUTION MITRE ATT&CK\n"
            f"-------------------------------------\n"
            f"Technique      : {mitre}\n"
            f"Justification  : {alert.mitre_justification or 'N/A'}\n"
            f"Description    : {alert.description}\n\n"
            f"4. PREUVES TECHNIQUES OBSERVÉES\n"
            f"-------------------------------\n"
            f"{ev_lines}\n\n"
            f"5. ACTIONS RECOMMANDÉES\n"
            f"-----------------------\n"
            f"{actions}\n\n"
            f"----------------------------------------------------------------\n"
            f"Message automatique généré par CyberGuard (aucun secret inclus).\n"
        )

    def _format_html_body(self, alert: AlertRecord) -> str:
        fg, bg = SEVERITY_COLORS.get(alert.severity, ("#334155", "#F1F5F9"))
        origin_lbl = html.escape(self._origin_label(alert.origin))
        context_badge = (
            "LABORATOIRE DE SIMULATION ISOLÉ" if alert.origin == "simulation" else "SURVEILLANCE ACTIVE"
        )
        mitre_line = (
            f"{html.escape(alert.mitre_technique_id)} — {html.escape(alert.mitre_technique_name or '')} "
            f"({html.escape(alert.mitre_tactic_id or '')} {html.escape(alert.mitre_tactic_name or '')})"
            if alert.mitre_technique_id
            else "Non attribuée (preuves techniques insuffisantes)"
        )
        ev_items = self._format_evidence_items(alert.evidence)
        ev_rows = "".join(
            f"<tr><td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;color:#475569;width:36%;font-weight:600;'>"
            f"{html.escape(k)}</td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;color:#0F172A;font-family:Consolas,monospace;font-size:13px;'>"
            f"{html.escape(v)}</td></tr>"
            for k, v in ev_items
        ) or (
            "<tr><td style='padding:6px 10px;color:#64748B;'>Aucune preuve complémentaire enregistrée.</td></tr>"
        )
        actions_li = "".join(
            f"<li style='margin-bottom:6px;'>{html.escape(act)}</li>"
            for act in self._recommended_actions(alert)
        )
        target_str = html.escape(self._format_target(alert))
        return (
            "<!DOCTYPE html><html lang='fr'><body style='margin:0;padding:20px;background:#F8FAFC;"
            "font-family:Segoe UI,Arial,sans-serif;color:#0F172A;'>"
            "<div style='max-width:680px;margin:0 auto;background:#FFFFFF;border:1px solid #E2E8F0;"
            "border-radius:8px;overflow:hidden;'>"
            "<div style='background:#0F172A;color:#FFFFFF;padding:18px 24px;'>"
            "<div style='font-size:12px;letter-spacing:0.08em;color:#94A3B8;text-transform:uppercase;'>"
            f"CyberGuard • {context_badge}</div>"
            f"<h2 style='margin:6px 0 0 0;font-size:20px;'>Alerte de sécurité : {html.escape(alert.attack_type)}</h2>"
            "</div>"
            "<div style='padding:20px 24px;'>"
            "<div style='margin-bottom:16px;'>"
            f"<span style='display:inline-block;padding:4px 10px;border-radius:4px;background:{bg};color:{fg};"
            f"font-weight:700;font-size:12px;'>{html.escape(alert.severity)}</span>"
            f"<span style='margin-left:10px;font-size:13px;color:#475569;'>Confiance : <strong>{alert.confidence:.1%}</strong>"
            f" • Réf. <code>{html.escape(alert.alert_id)}</code> • {html.escape(alert.timestamp)}</span>"
            "</div>"
            "<table style='width:100%;border-collapse:collapse;font-size:14px;margin-bottom:18px;'>"
            f"<tr><td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;color:#475569;width:36%;font-weight:600;'>Origine</td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;'>{origin_lbl}</td></tr>"
            f"<tr><td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;color:#475569;font-weight:600;'>IP Source</td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;font-family:Consolas,monospace;'>"
            f"{html.escape(alert.src_ip or 'Non renseignée')}</td></tr>"
            f"<tr><td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;color:#475569;font-weight:600;'>Cible</td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;'>{target_str}</td></tr>"
            f"<tr><td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;color:#475569;font-weight:600;'>Règle / Moteur</td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;'>"
            f"{html.escape(alert.rule_id or 'Détection comportementale / IA hybride')}</td></tr>"
            f"<tr><td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;color:#475569;font-weight:600;'>MITRE ATT&amp;CK</td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;'>{mitre_line}</td></tr>"
            f"<tr><td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;color:#475569;font-weight:600;'>Statut / Occurrences</td>"
            f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;'>{html.escape(alert.status)} ({alert.occurrence_count})</td></tr>"
            "</table>"
            "<h4 style='margin:0 0 6px 0;font-size:14px;color:#0F172A;'>Analyse technique</h4>"
            f"<p style='margin:0 0 8px 0;font-size:14px;line-height:1.5;color:#1E293B;'>{html.escape(alert.description)}</p>"
            + (
                f"<p style='margin:0 0 16px 0;font-size:13px;color:#475569;'><strong>Justification MITRE :</strong> "
                f"{html.escape(alert.mitre_justification)}</p>"
                if alert.mitre_justification
                else ""
            )
            + "<h4 style='margin:14px 0 6px 0;font-size:14px;color:#0F172A;'>Preuves techniques observées</h4>"
            f"<table style='width:100%;border-collapse:collapse;margin-bottom:16px;'>{ev_rows}</table>"
            "<div style='background:#F8FAFC;border-left:4px solid #2563EB;padding:12px 14px;border-radius:4px;'>"
            "<strong style='font-size:14px;color:#0F172A;'>Actions recommandées</strong>"
            f"<ul style='margin:8px 0 0 18px;padding:0;font-size:13px;color:#1E293B;'>{actions_li}</ul>"
            "</div>"
            "</div>"
            "<div style='background:#F1F5F9;padding:12px 24px;font-size:12px;color:#64748B;'>"
            "Notification automatique CyberGuard — Supervision Hybride. Usage interne autorisé."
            "</div></div></body></html>"
        )

    def send(self, alert: AlertRecord) -> list[NotificationResult]:
        if not self.config.is_configured:
            return [
                NotificationResult(
                    channel="EMAIL",
                    recipient_masked="non_configure",
                    status="NOT_CONFIGURED",
                    detail="Variables SMTP_HOST / SMTP_FROM / ALERT_EMAIL_TO non définies.",
                )
            ]

        existing_name, parsed_addr = parseaddr(self.config.sender)
        bare_addr = parsed_addr or self.config.sender
        display_name = existing_name or getattr(self.config, "sender_name", "CyberGuard")

        msg = EmailMessage()
        msg["Subject"] = self._format_subject(alert)
        msg["From"] = formataddr((display_name, bare_addr)) if display_name else bare_addr
        msg["To"] = ", ".join(self.config.recipients)
        msg.set_content(self._format_body(alert))
        msg.add_alternative(self._format_html_body(alert), subtype="html")

        masked = ", ".join(mask_recipient(r) for r in self.config.recipients)
        try:
            if self.config.port == 465:
                with smtplib.SMTP_SSL(self.config.host, self.config.port, timeout=10) as server:
                    if self.config.user and self.config.password:
                        server.login(self.config.user, self.config.password)
                    server.send_message(msg, from_addr=bare_addr)
            else:
                with smtplib.SMTP(self.config.host, self.config.port, timeout=10) as server:
                    if self.config.use_tls:
                        server.starttls()
                    if self.config.user and self.config.password:
                        server.login(self.config.user, self.config.password)
                    server.send_message(msg, from_addr=bare_addr)
            return [
                NotificationResult(
                    channel="EMAIL",
                    recipient_masked=masked,
                    status="SENT",
                    detail=f"E-mail envoyé via {self.config.host}:{self.config.port}",
                )
            ]
        except Exception as exc:
            return [
                NotificationResult(
                    channel="EMAIL",
                    recipient_masked=masked,
                    status="FAILED",
                    detail=f"Erreur SMTP : {type(exc).__name__}: {exc}",
                )
            ]


class SmsNotifier:
    """Client API SMS REST générique via requests."""

    def __init__(self, config: SmsConfig) -> None:
        self.config = config

    def send(self, alert: AlertRecord) -> list[NotificationResult]:
        if not self.config.is_configured:
            return [
                NotificationResult(
                    channel="SMS",
                    recipient_masked="non_configure",
                    status="NOT_CONFIGURED",
                    detail="Variables SMS_API_URL / ALERT_SMS_TO non définies.",
                )
            ]

        mitre_tag = f" [{alert.mitre_technique_id}]" if alert.mitre_technique_id else ""
        text = (
            f"CyberGuard {alert.severity}: {alert.attack_type}{mitre_tag} "
            f"({alert.origin}) src={alert.src_ip or 'N/A'} conf={alert.confidence:.0%}"
        )[:160]

        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.config.provider == "brevo":
            if self.config.api_key:
                headers["api-key"] = self.config.api_key
        elif self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        results: list[NotificationResult] = []
        for recipient in self.config.recipients:
            masked = mask_recipient(recipient)
            try:
                if self.config.provider == "brevo":
                    clean_num = re.sub(r"[\s+()\-]", "", recipient)
                    clean_sender = re.sub(r"[^A-Za-z0-9]", "", self.config.sender)[:11] or "CyberGuard"
                    payload = {
                        "sender": clean_sender,
                        "recipient": clean_num,
                        "content": text,
                        "type": "transactional",
                        "tag": f"cyberguard_{alert.severity.lower()}",
                        "unicodeEnabled": True,
                    }
                    resp = requests.post(
                        self.config.api_url,
                        json=payload,
                        headers=headers,
                        timeout=self.config.timeout_s,
                    )
                elif self.config.provider == "twilio":
                    resp = requests.post(
                        self.config.api_url,
                        data={"From": self.config.sender, "To": recipient, "Body": text},
                        auth=(self.config.account_sid, self.config.api_key) if self.config.account_sid else None,
                        timeout=self.config.timeout_s,
                    )
                else:
                    payload = {
                        "from": self.config.sender,
                        "to": recipient,
                        "message": text,
                        "alert_id": alert.alert_id,
                        "severity": alert.severity,
                    }
                    resp = requests.post(
                        self.config.api_url,
                        json=payload,
                        headers=headers,
                        timeout=self.config.timeout_s,
                    )
                if 200 <= resp.status_code < 300:
                    results.append(
                        NotificationResult(
                            channel="SMS",
                            recipient_masked=masked,
                            status="SENT",
                            detail=f"HTTP {resp.status_code}",
                        )
                    )
                else:
                    err_excerpt = (resp.text or "").strip().replace("\n", " ")[:160]
                    results.append(
                        NotificationResult(
                            channel="SMS",
                            recipient_masked=masked,
                            status="FAILED",
                            detail=f"HTTP {resp.status_code}: {err_excerpt}" if err_excerpt else f"HTTP {resp.status_code}",
                        )
                    )
            except Exception as exc:
                results.append(
                    NotificationResult(
                        channel="SMS",
                        recipient_masked=masked,
                        status="FAILED",
                        detail=f"Erreur API SMS : {type(exc).__name__}: {exc}",
                    )
                )
        return results
