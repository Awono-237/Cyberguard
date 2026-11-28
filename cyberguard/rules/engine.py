"""Moteur de règles expertes statiques (calibrées R0–R11) et dynamiques."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from cyberguard.datasets.schemas import DEFAULT_CFG

RULE_SPEC: dict[str, tuple[str, float, list[str], Any]] = {
    "PortScan": ("R1", 0.90, ["Flow Duration", "Total Fwd Packets", "SYN Flag Count", "Flow Packets/s"], True),
    "DDoS": ("R2", 0.92, ["Flow Packets/s", "Total Fwd Packets", "Flow Bytes/s", "Flow Duration"], False),
    "DoS lent": ("R3", 0.85, ["Flow Duration", "Flow Bytes/s", "FIN Flag Count"], "exces"),
    "FTP-Patator": ("R4", 0.88, ["Destination Port", "Flow IAT Std", "Packet Length Mean", "Packet Length Std"], False),
    "SSH-Patator": ("R5", 0.88, ["Destination Port", "Flow IAT Std", "Packet Length Mean", "Packet Length Std"], False),
    "Bot": ("R6", 0.82, ["Destination Port", "Flow IAT Std", "Flow Bytes/s", "Packet Length Std"], False),
    "DoS Hulk": ("R7", 0.87, ["Flow Bytes/s", "ACK Flag Count", "Fwd Packet Length Max", "Flow IAT Mean"], False),
    "DoS GoldenEye": ("R8", 0.85, ["FIN Flag Count", "ACK Flag Count", "Flow Duration", "Flow IAT Mean"], False),
    "Reconnaissance": ("R9", 0.80, ["Flow Duration", "Total Fwd Packets", "Flow Packets/s"], False),
    "DoS": ("R10", 0.80, ["Flow Packets/s", "Flow Bytes/s", "Total Fwd Packets"], False),
    "Exploits": ("R11", 0.80, ["Packet Length Mean", "Flow Bytes/s", "Flow Duration"], False),
}


def _encode_bounds(arr: np.ndarray) -> list[float | None]:
    return [None if np.isinf(v) else float(v) for v in arr]


def _decode_bounds(vals: list[float | None], default_sign: float) -> np.ndarray:
    return np.array([default_sign * np.inf if v is None else float(v) for v in vals], dtype=float)


class ExpertRuleEngine:
    """Moteur symbolique combinant règles statiques calibrées (R0–R11) et règles dynamiques."""

    def __init__(
        self,
        classes: list[str],
        key_names: list[str],
        benign_idx: int,
        r0_quantile: float = DEFAULT_CFG["r0_quantile"],
    ) -> None:
        self.classes = list(classes)
        self.cidx = {c: i for i, c in enumerate(self.classes)}
        self.key = list(key_names)
        self.f = {n: i for i, n in enumerate(self.key)}
        self.b = int(benign_idx)
        self.r0_quantile = float(r0_quantile)
        self.rules: list[dict[str, Any]] = []
        self.r0_lo: np.ndarray | None = None
        self.r0_hi: np.ndarray | None = None

    def calibrate(
        self,
        W_tr_key: np.ndarray,
        y_win: np.ndarray,
        pure_mask: np.ndarray | None = None,
    ) -> "ExpertRuleEngine":
        """Calibre les intervalles des règles R1–R11 et de normalité R0 sur les fenêtres pures."""
        pure = np.ones(len(y_win), dtype=bool) if pure_mask is None else np.asarray(pure_mask, dtype=bool)
        wm = W_tr_key.mean(axis=1)
        mb = (y_win == self.b) & pure
        if not mb.any():
            mb = y_win == self.b

        # Conserve d'éventuelles règles dynamiques déjà enregistrées
        dynamic_existing = [r for r in self.rules if r.get("dynamic", False)]
        self.rules = []

        for cls_name, (rid, wgt, spec_cols, extra) in RULE_SPEC.items():
            cols = [c for c in spec_cols if c in self.f]
            if len(cols) < 2:
                continue

            if isinstance(extra, str) and extra == "exces":
                if mb.sum() < 20:
                    continue
                j = [self.f[c] for c in cols]
                wmb = wm[mb]
                lo_list, hi_list = [], []
                for jj, col_name in zip(j, cols):
                    if col_name == "Flow Duration":
                        lo_list.append(float(np.percentile(wmb[:, jj], 98)))
                        hi_list.append(np.inf)
                    elif col_name == "Flow Bytes/s":
                        lo_list.append(0.0)
                        hi_list.append(float(np.percentile(wmb[:, jj], 2)))
                    else:
                        lo_list.append(0.0)
                        hi_list.append(0.5)
                lo, hi = np.array(lo_list, dtype=float), np.array(hi_list, dtype=float)
                conds = " ET ".join(f"{c} in [{l:.3g}, {h:.3g}]" for c, l, h in zip(cols, lo, hi))
                self.rules.append({
                    "id": rid,
                    "cls": -1,
                    "cls_name": cls_name,
                    "w": float(wgt),
                    "j": j,
                    "cols": cols,
                    "lo": lo,
                    "hi": hi,
                    "ports": False,
                    "min_ports": 0,
                    "virtuel": True,
                    "dynamic": False,
                    "text": (
                        f"SI {conds} ALORS {cls_name} : attaque lente hors périmètre "
                        f"multiclasse, évidence d'attaque (confiance {wgt:.2f})"
                    ),
                })
                continue

            if cls_name not in self.cidx:
                continue
            m = (y_win == self.cidx[cls_name]) & pure
            if m.sum() < 20:
                continue
            j = [self.f[c] for c in cols]
            lo = np.percentile(wm[m][:, j], 5, axis=0)
            hi = np.percentile(wm[m][:, j], 95, axis=0)
            eps = 0.02 * (hi - lo) + 1e-6 * np.maximum(np.abs(hi), 1.0)
            lo, hi = lo - eps, hi + eps
            use_ports = bool(extra) and ("Destination Port" in self.f)
            conds = " ET ".join(f"{c} in [{l:.3g}, {h:.3g}]" for c, l, h in zip(cols, lo, hi))
            if use_ports:
                conds += " ET >= 6 ports destination distincts dans la fenêtre"
            self.rules.append({
                "id": rid,
                "cls": cls_name,
                "cls_name": cls_name,
                "w": float(wgt),
                "j": j,
                "cols": cols,
                "lo": lo,
                "hi": hi,
                "ports": use_ports,
                "min_ports": 6 if use_ports else 0,
                "virtuel": False,
                "dynamic": False,
                "text": f"SI {conds} ALORS {cls_name} (confiance {wgt:.2f})",
            })

        self.rules.extend(dynamic_existing)
        q = self.r0_quantile
        self.r0_lo = np.percentile(wm[mb], q, axis=0)
        self.r0_hi = np.percentile(wm[mb], 100.0 - q, axis=0)
        return self

    def add_dynamic_rule(
        self,
        rule_id: str,
        target_class: str,
        weight: float,
        conditions: dict[str, tuple[float | None, float | None]],
        min_distinct_ports: int = 0,
        description: str = "",
    ) -> None:
        """Ajoute ou met à jour une règle dynamique SOC sur les variables clés."""
        if target_class not in self.cidx:
            raise ValueError(f"Classe cible inconnue : {target_class}")
        cols = [c for c in conditions if c in self.f]
        if not cols:
            raise ValueError("Aucune variable clé valide fournie dans conditions.")

        j = [self.f[c] for c in cols]
        lo = np.array([-np.inf if conditions[c][0] is None else float(conditions[c][0]) for c in cols], dtype=float)
        hi = np.array([np.inf if conditions[c][1] is None else float(conditions[c][1]) for c in cols], dtype=float)
        use_ports = min_distinct_ports > 0 and ("Destination Port" in self.f)
        cond_txt = " ET ".join(f"{c} in [{l:.3g}, {h:.3g}]" for c, l, h in zip(cols, lo, hi))
        if use_ports:
            cond_txt += f" ET >= {min_distinct_ports} ports destination distincts"

        self.remove_dynamic_rule(rule_id)
        self.rules.append({
            "id": rule_id,
            "cls": target_class,
            "cls_name": target_class,
            "w": float(weight),
            "j": j,
            "cols": cols,
            "lo": lo,
            "hi": hi,
            "ports": use_ports,
            "min_ports": int(min_distinct_ports),
            "virtuel": False,
            "dynamic": True,
            "text": description or f"[DYNAMIQUE] SI {cond_txt} ALORS {target_class} (confiance {weight:.2f})",
        })

    def remove_dynamic_rule(self, rule_id: str) -> bool:
        """Supprime une règle dynamique par son identifiant."""
        before = len(self.rules)
        self.rules = [r for r in self.rules if not (r.get("dynamic", False) and r["id"] == rule_id)]
        return len(self.rules) < before

    def list_rules(self) -> list[dict[str, Any]]:
        """Retourne un résumé lisible des règles configurées."""
        return [
            {
                "id": r["id"],
                "classe": r.get("cls_name", r["cls"]),
                "poids": r["w"],
                "dynamique": bool(r.get("dynamic", False)),
                "virtuelle": bool(r.get("virtuel", False)),
                "texte": r["text"],
            }
            for r in self.rules
        ]

    def _distinct_ports(self, W_key: np.ndarray) -> np.ndarray:
        p = np.sort(W_key[:, :, self.f["Destination Port"]], axis=1)
        return 1 + (np.diff(p, axis=1) != 0).sum(axis=1)

    def infer(
        self,
        W_key: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Évalue les règles sur un lot de fenêtres et renvoie (Pr, cov, wgt, rid, just, virt)."""
        if self.r0_lo is None or self.r0_hi is None:
            raise RuntimeError("Le moteur de règles doit être calibré ou chargé avant infer().")

        n, C = len(W_key), len(self.classes)
        wm = W_key.mean(axis=1)
        R = len(self.rules)
        fired = np.zeros((n, max(R, 1)), dtype=bool)
        wts = np.zeros(max(R, 1), dtype=float)
        cls_of = np.full(max(R, 1), -1, dtype=int)

        distinct_ports = self._distinct_ports(W_key) if "Destination Port" in self.f else None

        for k, rule in enumerate(self.rules):
            ok = np.all((wm[:, rule["j"]] >= rule["lo"]) & (wm[:, rule["j"]] <= rule["hi"]), axis=1)
            if rule.get("ports") and distinct_ports is not None:
                min_p = int(rule.get("min_ports", 6)) or 6
                ok &= distinct_ports >= min_p
            fired[:, k] = ok
            wts[k] = rule["w"]
            cls_of[k] = self.cidx.get(rule["cls"], -1)

        score = np.where(fired, wts[None, :], -1.0)
        best = score.argmax(axis=1)
        covered = score.max(axis=1) > 0

        in_range = np.all((wm >= self.r0_lo) & (wm <= self.r0_hi), axis=1)
        r0 = (~covered) & in_range

        P = np.full((n, C), 1.0 / C, dtype=np.float64)
        wgt = np.zeros(n, dtype=np.float64)
        rid = np.full(n, "ABSTENTION", dtype=object)
        just = np.full(n, "Aucune règle satisfaite : décision laissée au modèle profond", dtype=object)
        virt = np.zeros(n, dtype=bool)

        if covered.any():
            c_idx = cls_of[best[covered]]
            w_v = wts[best[covered]]
            blk = np.tile((1.0 - w_v)[:, None] / max(C - 1, 1), (1, C))

            real = c_idx >= 0
            if real.any():
                blk[np.flatnonzero(real), c_idx[real]] = w_v[real]

            # Correction R3 : pour une règle virtuelle d'attaque hors périmètre,
            # la classe bénigne reçoit la probabilité minimale (1 - w_v) / C,
            # garantissant que chaque classe d'attaque reste > P[benign].
            if (~real).any():
                bv = blk[~real]
                p_benign = (1.0 - w_v[~real]) / C
                p_attack = (1.0 - p_benign) / max(C - 1, 1)
                bv[:] = p_attack[:, None]
                bv[:, self.b] = p_benign
                blk[~real] = bv

            P[covered] = blk
            wgt[covered] = w_v
            rid[covered] = [self.rules[k]["id"] for k in best[covered]]
            just[covered] = [self.rules[k]["text"] for k in best[covered]]
            virt[covered] = ~real

        if r0.any():
            P[r0] = (1.0 - 0.95) / max(C - 1, 1)
            P[r0, self.b] = 0.95
            wgt[r0] = 0.95
            rid[r0] = "R0"
            just[r0] = "Flux dans les intervalles de comportement bénin appris, aucune règle d'attaque satisfaite"

        cov = (covered | r0).astype(np.float64)
        return P, cov, wgt, rid, just, virt

    def save(self, path: str) -> None:
        """Sérialise les règles calibrées, dynamiques et R0 au format JSON."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        serialized_rules = []
        for r in self.rules:
            serialized_rules.append({
                "id": r["id"],
                "cls": r["cls"],
                "cls_name": r.get("cls_name", r["cls"]),
                "w": float(r["w"]),
                "j": [int(x) for x in r["j"]],
                "cols": list(r.get("cols", [])),
                "lo": _encode_bounds(r["lo"]),
                "hi": _encode_bounds(r["hi"]),
                "ports": bool(r.get("ports", False)),
                "min_ports": int(r.get("min_ports", 0)),
                "virtuel": bool(r.get("virtuel", False)),
                "dynamic": bool(r.get("dynamic", False)),
                "text": r["text"],
            })

        payload = {
            "classes": self.classes,
            "key_names": self.key,
            "benign_idx": self.b,
            "r0_quantile": self.r0_quantile,
            "r0_lo": self.r0_lo.tolist() if self.r0_lo is not None else None,
            "r0_hi": self.r0_hi.tolist() if self.r0_hi is not None else None,
            "rules": serialized_rules,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "ExpertRuleEngine":
        """Recharge un moteur de règles calibré depuis JSON."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        eng = cls(
            classes=payload["classes"],
            key_names=payload["key_names"],
            benign_idx=int(payload["benign_idx"]),
            r0_quantile=float(payload.get("r0_quantile", DEFAULT_CFG["r0_quantile"])),
        )
        eng.r0_lo = np.array(payload["r0_lo"], dtype=float) if payload["r0_lo"] is not None else None
        eng.r0_hi = np.array(payload["r0_hi"], dtype=float) if payload["r0_hi"] is not None else None
        eng.rules = []
        for r in payload["rules"]:
            eng.rules.append({
                "id": r["id"],
                "cls": r["cls"],
                "cls_name": r.get("cls_name", r["cls"]),
                "w": float(r["w"]),
                "j": [int(x) for x in r["j"]],
                "cols": list(r.get("cols", [])),
                "lo": _decode_bounds(r["lo"], -1.0),
                "hi": _decode_bounds(r["hi"], 1.0),
                "ports": bool(r.get("ports", False)),
                "min_ports": int(r.get("min_ports", 0)),
                "virtuel": bool(r.get("virtuel", False)),
                "dynamic": bool(r.get("dynamic", False)),
                "text": r["text"],
            })
        return eng
