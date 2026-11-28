"""Surveillance réseau : détection comportementale et transmission vers CNN-LSTM + Règles."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cyberguard.alerts import AlertManager
from cyberguard.pipeline import PipelineBundle, analyze_dataframe

from .collector import collect_network_events

AUTH_PORTS: frozenset[int] = frozenset({21, 22, 23, 3389, 445, 5900})


class NetworkMonitor:
    """Analyse les flux réseau et transmet les événements au moteur hybride + AlertManager."""

    def __init__(
        self,
        bundle: PipelineBundle | None = None,
        alert_manager: AlertManager | None = None,
        portscan_distinct_ports: int = 6,
        bruteforce_min_attempts: int = 5,
        dos_pps_threshold: float = 1000.0,
        dos_bps_threshold: float = 1_000_000.0,
        dos_flow_burst: int = 25,
    ) -> None:
        self.bundle = bundle
        self.alert_manager = alert_manager
        self.portscan_distinct_ports = int(portscan_distinct_ports)
        self.bruteforce_min_attempts = int(bruteforce_min_attempts)
        self.dos_pps_threshold = float(dos_pps_threshold)
        self.dos_bps_threshold = float(dos_bps_threshold)
        self.dos_flow_burst = int(dos_flow_burst)

    def _can_run_cnn_lstm(self, df: pd.DataFrame) -> tuple[bool, str]:
        if self.bundle is None:
            return False, "Aucun PipelineBundle CNN-LSTM chargé."
        if len(df) < self.bundle.artifacts.window:
            return False, f"Nombre de flux ({len(df)}) inférieur à la fenêtre ({self.bundle.artifacts.window})."

        expected = set(self.bundle.artifacts.cat_encoder.numeric_cols)
        present = set(df.columns)
        if not expected:
            return False, "Schéma de caractéristiques attendu vide."
        overlap = len(expected & present) / len(expected)
        if overlap < 0.70:
            return (
                False,
                f"Couverture de schéma insuffisante pour CNN-LSTM ({overlap:.0%} des variables attendues) : "
                "analyse effectuée par le détecteur comportemental réseau.",
            )
        return True, "OK"

    def _behavioral_detections(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Détecte scans de ports, Brute Force, DoS/DDoS et anomalies par analyse des flux."""
        detections: list[dict[str, Any]] = []
        if df.empty:
            return detections

        work = df.copy()
        if "src_id" not in work.columns:
            work["src_id"] = "source_inconnue"
        if "dst_ip" not in work.columns:
            work["dst_ip"] = "cible_inconnue"

        port_col = "Destination Port" if "Destination Port" in work.columns else ("dst_port" if "dst_port" in work.columns else None)
        pps_col = "Flow Packets/s" if "Flow Packets/s" in work.columns else ("rate" if "rate" in work.columns else None)
        bps_col = "Flow Bytes/s" if "Flow Bytes/s" in work.columns else ("sload" if "sload" in work.columns else None)
        dur_col = "Flow Duration" if "Flow Duration" in work.columns else ("dur" if "dur" in work.columns else None)

        for src_ip, grp in work.groupby("src_id", sort=False):
            dst_ip = str(grp["dst_ip"].iloc[0])

            # 1. Scan de ports (exige un signal de sonde ou un grand nombre de ports distincts)
            if port_col is not None:
                ports = pd.to_numeric(grp[port_col], errors="coerce").dropna().astype(int)
                n_distinct = int(ports.nunique())
                if n_distinct >= self.portscan_distinct_ports:
                    has_syn = "SYN Flag Count" in grp.columns
                    has_state = "conn_state" in grp.columns
                    syn_ratio = float(pd.to_numeric(grp["SYN Flag Count"], errors="coerce").fillna(0).mean()) if has_syn else 0.0
                    failed_ratio = float(grp["conn_state"].isin(["REJ", "RSTO", "RSTR", "S0"]).mean()) if has_state else 0.0
                    is_probe = (
                        (has_syn and syn_ratio >= 0.30)
                        or (has_state and failed_ratio >= 0.30)
                        or (not has_syn and not has_state and n_distinct >= max(self.portscan_distinct_ports, 15))
                    )
                    if is_probe:
                        conf = min(0.98, 0.72 + 0.02 * min(n_distinct, 13))
                        detections.append({
                            "attack_type": "PortScan",
                            "confidence": round(conf, 4),
                            "src_ip": str(src_ip),
                            "dst_ip": dst_ip,
                            "dst_port": int(ports.iloc[0]),
                            "rule_id": "NET_PORTSCAN",
                            "description": f"Scan de ports détecté depuis {src_ip} ({n_distinct} ports destination distincts sur {len(grp)} flux).",
                            "evidence": {
                                "distinct_ports": n_distinct,
                                "flow_count": int(len(grp)),
                                "syn_ratio": round(syn_ratio, 3),
                                "failed_ratio": round(failed_ratio, 3),
                            },
                        })

                # 2. Tentatives de Brute Force sur ports d'authentification
                auth_mask = ports.isin(AUTH_PORTS)
                if auth_mask.any():
                    auth_grp = grp.loc[auth_mask.index[auth_mask]]
                    for dport, pgrp in auth_grp.groupby(ports[auth_mask]):
                        n_att = int(len(pgrp))
                        if n_att >= self.bruteforce_min_attempts:
                            has_state = "conn_state" in pgrp.columns
                            failed_ratio = float(pgrp["conn_state"].isin(["REJ", "RSTO", "RSTR", "S0"]).mean()) if has_state else 0.0
                            # Sans conn_state (ex. CSV flux), écarter le bruit SMB/445 à paquets longs
                            if has_state and failed_ratio < 0.25 and n_att < 10:
                                continue
                            if not has_state and int(dport) == 445:
                                continue
                            if not has_state and "Packet Length Mean" in pgrp.columns:
                                mean_plen = float(pd.to_numeric(pgrp["Packet Length Mean"], errors="coerce").fillna(0).mean())
                                if mean_plen > 400:
                                    continue
                            attack_name = (
                                "FTP-Patator" if int(dport) == 21
                                else ("SSH-Patator" if int(dport) == 22 else "Brute Force")
                            )
                            conf = min(0.97, 0.74 + 0.02 * min(n_att, 10) + 0.10 * failed_ratio)
                            detections.append({
                                "attack_type": attack_name,
                                "confidence": round(conf, 4),
                                "src_ip": str(src_ip),
                                "dst_ip": str(pgrp["dst_ip"].iloc[0]),
                                "dst_port": int(dport),
                                "rule_id": "NET_BRUTEFORCE",
                                "description": (
                                    f"Tentatives répétées de connexion ({n_att} flux) vers le port "
                                    f"d'authentification {int(dport)} depuis {src_ip}."
                                ),
                                "evidence": {
                                    "attempts": n_att,
                                    "dst_port": int(dport),
                                    "failed_ratio": round(failed_ratio, 3),
                                },
                            })

            # 3. Comportements DoS / DDoS (une rafale exige aussi un débit élevé pps/bps)
            max_pps = float(pd.to_numeric(grp[pps_col], errors="coerce").fillna(0).max()) if pps_col else 0.0
            max_bps = float(pd.to_numeric(grp[bps_col], errors="coerce").fillna(0).max()) if bps_col else 0.0
            burst_with_rate = (len(grp) >= self.dos_flow_burst) and (max_pps >= 200.0 or max_bps >= 200_000.0)
            if max_pps >= self.dos_pps_threshold or max_bps >= self.dos_bps_threshold or burst_with_rate:
                top_port = int(pd.to_numeric(grp[port_col], errors="coerce").dropna().mode().iloc[0]) if (port_col and not grp[port_col].dropna().empty) else None
                conf = min(0.98, 0.78 + (0.10 if max_pps >= self.dos_pps_threshold else 0.0) + (0.08 if max_bps >= self.dos_bps_threshold else 0.0))
                detections.append({
                    "attack_type": "DDoS" if len(grp) >= self.dos_flow_burst else "DoS",
                    "confidence": round(conf, 4),
                    "src_ip": str(src_ip),
                    "dst_ip": dst_ip,
                    "dst_port": top_port,
                    "rule_id": "NET_DOS",
                    "description": (
                        f"Trafic volumétrique suspect depuis {src_ip} "
                        f"(flux={len(grp)}, max_pps={max_pps:.1f}, max_bps={max_bps:.1f})."
                    ),
                    "evidence": {
                        "flow_count": int(len(grp)),
                        "packets_per_sec": round(max_pps, 2),
                        "bytes_per_sec": round(max_bps, 2),
                        "dst_port": top_port,
                    },
                })

            # 4. Anomalies réseau génériques (durée extrême à débit nul ou paquets aberrants)
            if dur_col and bps_col:
                durs = pd.to_numeric(grp[dur_col], errors="coerce").fillna(0)
                bps = pd.to_numeric(grp[bps_col], errors="coerce").fillna(0)
                anom = grp[(durs > 60_000_000) & (bps < 50.0)]
                if len(anom) >= 3:
                    detections.append({
                        "attack_type": "Anomalie réseau",
                        "confidence": 0.65,
                        "src_ip": str(src_ip),
                        "dst_ip": dst_ip,
                        "dst_port": None,
                        "rule_id": "NET_ANOMALY_SLOW",
                        "description": f"Connexions anormalement longues à très faible débit détectées depuis {src_ip} ({len(anom)} flux).",
                        "evidence": {"slow_flows": int(len(anom))},
                    })

        return detections

    def analyze(
        self,
        source: str | pd.DataFrame | list[dict[str, Any]],
        *,
        origin: str = "surveillance_reseau",
        fmt: str = "auto",
        notify: bool = True,
    ) -> dict[str, Any]:
        """Analyse un flux réseau, exécute CNN-LSTM + règles si compatible et émet les alertes."""
        df = collect_network_events(source, fmt=fmt)
        behavioral = self._behavioral_detections(df)

        can_dl, dl_reason = self._can_run_cnn_lstm(df)
        ai_result: dict[str, Any] | None = None
        ai_detections: list[dict[str, Any]] = []

        if can_dl and self.bundle is not None:
            ai_result = analyze_dataframe(df, self.bundle)
            pred_df = ai_result["predictions_df"]
            benign_name = self.bundle.artifacts.benign_name
            attack_rows = pred_df[pred_df["prediction"] != benign_name]
            for _, row in attack_rows.iterrows():
                end_idx = int(row["window_end_row"])
                src_val = str(df.iloc[end_idx]["src_id"]) if "src_id" in df.columns and end_idx < len(df) else None
                dst_port_val = (
                    int(df.iloc[end_idx]["Destination Port"])
                    if "Destination Port" in df.columns and end_idx < len(df) and pd.notna(df.iloc[end_idx]["Destination Port"])
                    else None
                )
                ai_detections.append({
                    "attack_type": str(row["prediction"]),
                    "confidence": float(row["confiance_hybride"]),
                    "src_ip": src_val,
                    "dst_ip": None,
                    "dst_port": dst_port_val,
                    "rule_id": str(row["regle_declenchee"]),
                    "status_hint": str(row["statut"]),
                    "description": f"[CNN-LSTM + Règles] {row['prediction']} : {row['justification']}",
                    "evidence": {
                        "alpha": float(row["alpha"]),
                        "confiance_dl": float(row["confiance_dl"]),
                        "rule_id": str(row["regle_declenchee"]),
                        "dst_port": dst_port_val,
                    },
                })

        all_detections = behavioral + ai_detections
        alerts_created: list[dict[str, Any]] = []
        if self.alert_manager is not None:
            for det in all_detections:
                res = self.alert_manager.process_detection(
                    origin=origin,
                    attack_type=det["attack_type"],
                    confidence=det["confidence"],
                    description=det["description"],
                    src_ip=det.get("src_ip"),
                    dst_ip=det.get("dst_ip"),
                    dst_port=det.get("dst_port"),
                    rule_id=det.get("rule_id"),
                    status_hint=det.get("status_hint", "alerte"),
                    evidence=det.get("evidence"),
                    notify=notify,
                )
                alerts_created.append(res)

        return {
            "n_flows": int(len(df)),
            "cnn_lstm_executed": can_dl,
            "cnn_lstm_status": dl_reason,
            "behavioral_detections": behavioral,
            "ai_detections": ai_detections,
            "total_detections": len(all_detections),
            "alerts_dispatched": alerts_created,
            "ai_raw": ai_result,
        }
