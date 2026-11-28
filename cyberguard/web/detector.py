"""Détecteur web indépendant (SQLi, XSS, Directory Traversal, Brute Force HTTP, anomalies)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd

from cyberguard.alerts import AlertManager

from .features import extract_web_features
from .parser import HttpEvent, parse_http_events


class WebMonitor:
    """Analyse les requêtes/logs HTTP avec des caractéristiques et règles dédiées au web."""

    def __init__(
        self,
        alert_manager: AlertManager | None = None,
        bruteforce_min_attempts: int = 5,
        dirbust_404_threshold: int = 10,
        long_url_threshold: int = 1500,
    ) -> None:
        self.alert_manager = alert_manager
        self.bruteforce_min_attempts = int(bruteforce_min_attempts)
        self.dirbust_404_threshold = int(dirbust_404_threshold)
        self.long_url_threshold = int(long_url_threshold)

    def analyze(
        self,
        source: str | pd.DataFrame | list[dict[str, Any]] | list[HttpEvent],
        *,
        origin: str = "surveillance_web",
        notify: bool = True,
    ) -> dict[str, Any]:
        """Analyse un lot de requêtes HTTP sans utiliser le CNN-LSTM réseau."""
        events = parse_http_events(source)
        features_list: list[dict[str, Any]] = []
        detections: list[dict[str, Any]] = []

        auth_attempts_by_ip: dict[tuple[str, str], int] = defaultdict(int)
        not_found_by_ip: dict[str, int] = defaultdict(int)
        scanner_seen: set[tuple[str, str]] = set()

        for ev in events:
            feat = extract_web_features(ev)
            features_list.append(feat)

            if feat["sqli_hits"]:
                hits = feat["sqli_hits"]
                conf = min(0.99, 0.78 + 0.07 * len(hits))
                detections.append({
                    "attack_type": "SQL Injection",
                    "confidence": round(conf, 4),
                    "src_ip": ev.src_ip,
                    "endpoint": ev.endpoint,
                    "rule_id": "WEB_SQLI",
                    "description": f"Tentative d'injection SQL sur {ev.endpoint} ({', '.join(hits)}).",
                    "evidence": {
                        "matched_patterns": hits,
                        "method": ev.method,
                        "endpoint": ev.endpoint,
                        "payload_preview": feat["decoded_preview"],
                    },
                })

            if feat["xss_hits"]:
                hits = feat["xss_hits"]
                conf = min(0.98, 0.76 + 0.07 * len(hits))
                detections.append({
                    "attack_type": "XSS",
                    "confidence": round(conf, 4),
                    "src_ip": ev.src_ip,
                    "endpoint": ev.endpoint,
                    "rule_id": "WEB_XSS",
                    "description": f"Tentative d'attaque XSS sur {ev.endpoint} ({', '.join(hits)}).",
                    "evidence": {
                        "matched_patterns": hits,
                        "method": ev.method,
                        "endpoint": ev.endpoint,
                        "payload_preview": feat["decoded_preview"],
                    },
                })

            if feat["traversal_hits"]:
                hits = feat["traversal_hits"]
                conf = min(0.98, 0.77 + 0.08 * len(hits))
                detections.append({
                    "attack_type": "Directory Traversal",
                    "confidence": round(conf, 4),
                    "src_ip": ev.src_ip,
                    "endpoint": ev.endpoint,
                    "rule_id": "WEB_TRAVERSAL",
                    "description": f"Tentative de Directory Traversal sur {ev.endpoint} ({', '.join(hits)}).",
                    "evidence": {
                        "matched_patterns": hits,
                        "method": ev.method,
                        "endpoint": ev.endpoint,
                        "payload_preview": feat["decoded_preview"],
                    },
                })

            if feat["is_auth_endpoint"] and ev.status_code in (401, 403, 429):
                auth_attempts_by_ip[(ev.src_ip, ev.endpoint)] += 1

            if ev.status_code == 404:
                not_found_by_ip[ev.src_ip] += 1

            if feat["scanner_agent"] and (ev.src_ip, feat["scanner_agent"]) not in scanner_seen:
                scanner_seen.add((ev.src_ip, feat["scanner_agent"]))
                detections.append({
                    "attack_type": "Comportement HTTP suspect",
                    "confidence": 0.85,
                    "src_ip": ev.src_ip,
                    "endpoint": ev.endpoint,
                    "rule_id": "WEB_SCANNER_UA",
                    "description": f"Scanner automatisé détecté ({feat['scanner_agent']}) depuis {ev.src_ip}.",
                    "evidence": {
                        "scanner_agent": feat["scanner_agent"],
                        "endpoint": ev.endpoint,
                    },
                })

            if feat["unusual_method"] or feat["url_length"] >= self.long_url_threshold:
                detections.append({
                    "attack_type": "Comportement HTTP suspect",
                    "confidence": 0.65,
                    "src_ip": ev.src_ip,
                    "endpoint": ev.endpoint,
                    "rule_id": "WEB_HTTP_ANOMALY",
                    "description": (
                        f"Requête HTTP atypique depuis {ev.src_ip} "
                        f"(méthode={ev.method}, longueur_url={feat['url_length']})."
                    ),
                    "evidence": {
                        "method": ev.method,
                        "url_length": feat["url_length"],
                    },
                })

        # Agrégations par IP : Brute Force HTTP et énumération 404
        for (src_ip, endpoint), count in auth_attempts_by_ip.items():
            if count >= self.bruteforce_min_attempts:
                conf = min(0.97, 0.75 + 0.03 * min(count, 7))
                detections.append({
                    "attack_type": "Brute Force HTTP",
                    "confidence": round(conf, 4),
                    "src_ip": src_ip,
                    "endpoint": endpoint,
                    "rule_id": "WEB_BRUTEFORCE",
                    "description": f"Tentative de Brute Force HTTP sur {endpoint} depuis {src_ip} ({count} essais).",
                    "evidence": {
                        "attempts": count,
                        "endpoint": endpoint,
                    },
                })

        for src_ip, count_404 in not_found_by_ip.items():
            if count_404 >= self.dirbust_404_threshold:
                detections.append({
                    "attack_type": "Comportement HTTP suspect",
                    "confidence": 0.80,
                    "src_ip": src_ip,
                    "endpoint": "/",
                    "rule_id": "WEB_DIRBUST_404",
                    "description": f"Rafale d'erreurs HTTP 404 depuis {src_ip} ({count_404} requêtes).",
                    "evidence": {"not_found_count": count_404},
                })

        alerts_dispatched: list[dict[str, Any]] = []
        if self.alert_manager is not None:
            for det in detections:
                res = self.alert_manager.process_detection(
                    origin=origin,
                    attack_type=det["attack_type"],
                    confidence=det["confidence"],
                    description=det["description"],
                    src_ip=det.get("src_ip"),
                    endpoint=det.get("endpoint"),
                    rule_id=det.get("rule_id"),
                    evidence=det.get("evidence"),
                    notify=notify,
                )
                alerts_dispatched.append(res)

        return {
            "n_requests": len(events),
            "features_df": pd.DataFrame(features_list) if features_list else pd.DataFrame(),
            "detections": detections,
            "total_detections": len(detections),
            "alerts_dispatched": alerts_dispatched,
        }
