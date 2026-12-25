"""Innovation CyberGuard : Moteur de Règles Expertes spécifiques au domaine (CIC-IDS2017, UNSW-NB15, WSN-DS)
et Fusion Adaptative Neuro-Symbolique sur l'architecture CNN-LSTM (Halbouni et al., 2022).

Principe scientifique (zéro fuite de données) :
1. Couche 1 - Règles Expertes Métier (Protocole) :
   - WSN-DS (LEACH) : Blackhole (Is_CH=1 & Data_Sent_To_BS=0), Flooding (ADV_S élevé),
     Grayhole (chute sélective Data_Sent_To_BS / DATA_R), TDMA (SCH_S/JOIN_R), Normal (R0).
   - CIC-IDS2017 : DoS/DDoS, PortScan, Web Attack (empreinte TCP/HTTP), FTP-Patator, SSH-Patator, Normal (R0).
   - UNSW-NB15 : Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms, Normal (R0).
2. Couche 2 - Règles Symboliques Induites de Haute Précision :
   Extraites uniquement sur le pli d'entraînement dans l'espace physique des variables brutes
   (profondeur bornée, clauses SI...ET...ALORS lisibles et auditées, filtrées par précision empirique).
3. Fusion Adaptative Neuro-Symbolique :
   alpha(x) = sigmoid(beta^T * g(x)) appris exclusivement sur le pli de Validation par L-BFGS-B :
   S_hybride(x) = alpha(x) * P_CNN_LSTM(x) + (1 - alpha(x)) * P_regles(x)
   complété par un arbitrage calibré (réduction du FAR sur R0 + sauvetage des classes minoritaires).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit as sigmoid_sp
from sklearn.tree import DecisionTreeClassifier


def _norm_entropy_confidence(P: np.ndarray) -> np.ndarray:
    """Confiance normalisée u(P) = 1 - H(P) / log(C) dans [0, 1]."""
    C = max(P.shape[1], 2)
    P_clip = np.clip(P, 1e-12, 1.0)
    ent = -(P_clip * np.log(P_clip)).sum(axis=1) / np.log(C)
    return np.clip(1.0 - ent, 0.0, 1.0)


def _extract_tree_rules_text(
    tree: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    prefix: str,
    min_precision: float = 0.85,
    min_support: int = 15,
    max_rules: int = 18,
) -> list[dict[str, Any]]:
    """Convertit les feuilles les plus pures d'un arbre borné en règles SI...ALORS lisibles."""
    t = tree.tree_
    rules_found: list[dict[str, Any]] = []

    def recurse(node: int, conds: list[str]) -> None:
        if t.feature[node] == -2:  # feuille
            probs = t.value[node][0]
            total = int(t.n_node_samples[node])
            if total < min_support:
                return
            p_sum = float(probs.sum())
            cls_idx = int(np.argmax(probs))
            prec = float(probs[cls_idx] / max(p_sum, 1e-12))
            if prec >= min_precision:
                rules_found.append({
                    "id": "",
                    "cls_idx": cls_idx,
                    "cls_name": class_names[cls_idx],
                    "precision": round(prec, 4),
                    "support": total,
                    "condition": " ET ".join(conds[:5]) + (" ET ..." if len(conds) > 5 else ""),
                })
            return
        fname = feature_names[int(t.feature[node])]
        thr = float(t.threshold[node])
        recurse(int(t.children_left[node]), conds + [f"{fname} <= {thr:.3g}"])
        recurse(int(t.children_right[node]), conds + [f"{fname} > {thr:.3g}"])

    recurse(0, [])
    # Sélectionne les meilleures règles diversifiées par classe
    selected: list[dict[str, Any]] = []
    per_cls_limit = max(2, max_rules // max(len(class_names), 1))
    for c_idx in range(len(class_names)):
        c_rules = [r for r in rules_found if r["cls_idx"] == c_idx]
        c_rules.sort(key=lambda r: (-r["precision"], -r["support"]))
        selected.extend(c_rules[:per_cls_limit])

    selected.sort(key=lambda r: (r["cls_idx"], -r["precision"], -r["support"]))
    for i, r in enumerate(selected[:max_rules], start=1):
        r["id"] = f"{prefix}_S{i}"
    return selected[:max_rules]


class DomainExpertRuleEngine:
    """Moteur de règles expertes hybride (Règles Protocole Métier + Clauses Symboliques Calibrées)."""

    def __init__(
        self,
        dataset_name: str,
        class_names: list[str],
        feature_names: list[str],
        normal_idx: int = 0,
        seed: int = 42,
    ) -> None:
        self.dataset_name = dataset_name
        self.class_names = list(class_names)
        self.n_classes = len(self.class_names)
        self.feature_names = list(feature_names)
        self.fidx = {n: i for i, n in enumerate(self.feature_names)}
        self.normal_idx = int(normal_idx)
        self.seed = int(seed)

        self.domain_rules: list[dict[str, Any]] = []
        self.symbolic_trees: list[DecisionTreeClassifier] = []
        self.symbolic_catalog: list[dict[str, Any]] = []
        self.calibrated: bool = False

    def _col(self, X: np.ndarray, name: str) -> np.ndarray | None:
        idx = self.fidx.get(name)
        if idx is None:
            return None
        return X[:, idx]

    def _build_domain_rules(self, X_tr: np.ndarray, y_tr: np.ndarray) -> None:
        """Calibre les règles métier explicites sur X_tr selon les protocoles du dataset."""
        self.domain_rules = []
        c2i = {c: i for i, c in enumerate(self.class_names)}

        def _register(rid: str, cls_name: str, mask_tr: np.ndarray, desc: str, fn_spec: dict[str, Any]) -> None:
            if cls_name not in c2i:
                return
            c_idx = c2i[cls_name]
            n_fire = int(mask_tr.sum())
            if n_fire < 5:
                return
            prec = float((y_tr[mask_tr] == c_idx).mean())
            if prec < 0.55:
                return
            self.domain_rules.append({
                "id": rid,
                "cls_idx": c_idx,
                "cls_name": cls_name,
                "precision": round(prec, 4),
                "support": n_fire,
                "description": desc,
                "spec": fn_spec,
            })

        if self.dataset_name == "wsn_ds":
            is_ch = self._col(X_tr, "Is_CH")
            adv_s = self._col(X_tr, "ADV_S")
            sch_s = self._col(X_tr, "SCH_S")
            data_r = self._col(X_tr, "DATA_R")
            data_bs = self._col(X_tr, "Data_Sent_To_BS")
            join_r = self._col(X_tr, "JOIN_R")
            energy = self._col(X_tr, "Expaned Energy")

            if all(v is not None for v in (is_ch, adv_s, sch_s, data_r, data_bs)):
                # R_WSN_0 : Noeud capteur normal non-CH silencieux sur ADV/SCH
                m_norm = (is_ch == 0) & (adv_s == 0) & (sch_s == 0)
                _register(
                    "R_WSN_0", "Normal", m_norm,
                    "SI Is_CH == 0 ET ADV_S == 0 ET SCH_S == 0 ALORS Normal (membre LEACH standard)",
                    {"kind": "wsn_normal"},
                )
                # R_WSN_1 : Blackhole (CH qui annonce 1 ADV et n'envoie AUCUNE donnée à la BS)
                m_bh = (is_ch == 1) & (adv_s == 1) & (data_bs == 0) & (data_r > 0)
                _register(
                    "R_WSN_1", "Blackhole", m_bh,
                    "SI Is_CH == 1 ET ADV_S == 1 ET DATA_R > 0 ET Data_Sent_To_BS == 0 ALORS Blackhole",
                    {"kind": "wsn_blackhole"},
                )
                # R_WSN_2 : Flooding (CH inondant le réseau de messages HELLO/ADV_S >= 2)
                m_fl = (is_ch == 1) & (adv_s >= 2)
                _register(
                    "R_WSN_2", "Flooding", m_fl,
                    "SI Is_CH == 1 ET ADV_S >= 2 ALORS Flooding (inondation HELLO/ADV LEACH)",
                    {"kind": "wsn_flooding"},
                )
                # R_WSN_3 : Grayhole (CH qui transmet partiellement Data_Sent_To_BS < DATA_R)
                m_gh = (is_ch == 1) & (adv_s == 1) & (data_bs > 0) & (data_r > 0) & (data_bs < 0.65 * data_r)
                _register(
                    "R_WSN_3", "Grayhole", m_gh,
                    "SI Is_CH == 1 ET ADV_S == 1 ET 0 < Data_Sent_To_BS < 0.65 * DATA_R ALORS Grayhole",
                    {"kind": "wsn_grayhole"},
                )
                # R_WSN_4 : TDMA / Scheduling (CH avec diffusion de slots SCH_S anormale)
                if join_r is not None:
                    q_sch = float(np.percentile(sch_s[y_tr == c2i.get("TDMA", -1)], 25)) if "TDMA" in c2i and (y_tr == c2i["TDMA"]).any() else 2.0
                    q_sch = max(q_sch, 2.0)
                    m_tdma = (is_ch == 1) & (adv_s <= 1) & (sch_s >= q_sch) & (data_r == 0)
                    _register(
                        "R_WSN_4", "TDMA", m_tdma,
                        f"SI Is_CH == 1 ET ADV_S <= 1 ET SCH_S >= {q_sch:.1f} ET DATA_R == 0 ALORS TDMA",
                        {"kind": "wsn_tdma", "q_sch": q_sch},
                    )

        elif self.dataset_name == "cicids2017":
            dur = self._col(X_tr, "Flow Duration")
            pps = self._col(X_tr, "Flow Packets/s")
            fwd_pkts = self._col(X_tr, "Total Fwd Packets")
            fwd_len = self._col(X_tr, "Fwd Packets Length Total")
            psh = self._col(X_tr, "PSH Flag Count")
            win_f = self._col(X_tr, "Init Fwd Win Bytes")
            bwd_std = self._col(X_tr, "Bwd Packet Length Std")

            # PortScan : rafale ultra-courte, 1-2 paquets Fwd, charge quasi nulle
            if all(v is not None for v in (dur, fwd_pkts, fwd_len, pps)):
                if "PortScan" in c2i and (y_tr == c2i["PortScan"]).sum() >= 20:
                    m_ps_cls = y_tr == c2i["PortScan"]
                    dur_hi = float(np.percentile(dur[m_ps_cls], 90))
                    len_hi = float(np.percentile(fwd_len[m_ps_cls], 90))
                    m_ps = (dur <= dur_hi) & (fwd_pkts <= 2) & (fwd_len <= len_hi) & (pps >= 1000.0)
                    _register(
                        "R_CIC_PS", "PortScan", m_ps,
                        f"SI Flow Duration <= {dur_hi:.1f} ET Total Fwd Packets <= 2 ET Fwd Len <= {len_hi:.1f} ET Flow Packets/s >= 1000 ALORS PortScan",
                        {"kind": "cic_portscan", "dur_hi": dur_hi, "len_hi": len_hi},
                    )
            # DoS volumétrique : forte variance Bwd Packet Length Std ou débit extrême
            if all(v is not None for v in (bwd_std, pps)):
                if "DoS" in c2i and (y_tr == c2i["DoS"]).sum() >= 50:
                    q_bwd = float(np.percentile(bwd_std[y_tr == self.normal_idx], 99.2))
                    m_dos = bwd_std > q_bwd
                    _register(
                        "R_CIC_DOS", "DoS", m_dos,
                        f"SI Bwd Packet Length Std > {q_bwd:.1f} ALORS DoS (signature volumétrique Hulk/DDoS)",
                        {"kind": "cic_dos", "q_bwd": q_bwd},
                    )
            # Web Attack : empreinte fenêtre TCP HTTP + PSH
            if all(v is not None for v in (win_f, psh, dur)):
                if "Web Attack" in c2i and (y_tr == c2i["Web Attack"]).sum() >= 20:
                    m_wa_cls = y_tr == c2i["Web Attack"]
                    w_lo = float(np.percentile(win_f[m_wa_cls], 10))
                    w_hi = float(np.percentile(win_f[m_wa_cls], 90))
                    m_wa = (win_f >= w_lo) & (win_f <= w_hi) & (psh >= 1) & (dur > 1e5)
                    _register(
                        "R_CIC_WEB", "Web Attack", m_wa,
                        f"SI Init Fwd Win Bytes in [{w_lo:.0f}, {w_hi:.0f}] ET PSH >= 1 ET Flow Duration > 1e5 ALORS Web Attack",
                        {"kind": "cic_web", "w_lo": w_lo, "w_hi": w_hi},
                    )

        elif self.dataset_name == "unsw_nb15":
            sttl = self._col(X_tr, "sttl")
            dttl = self._col(X_tr, "dttl")
            ct_sttl = self._col(X_tr, "ct_state_ttl")
            sbytes = self._col(X_tr, "sbytes")
            dbytes = self._col(X_tr, "dbytes")
            rate = self._col(X_tr, "rate")

            if all(v is not None for v in (sttl, dttl, ct_sttl)):
                # Normal : TTL symétrique standard et ct_state_ttl == 0
                m_norm = (sttl <= 64) & (dttl > 0) & (dttl <= 64) & (ct_sttl == 0)
                _register(
                    "R_UNSW_0", "Normal", m_norm,
                    "SI sttl <= 64 ET 0 < dttl <= 64 ET ct_state_ttl == 0 ALORS Normal (handshake équilibré)",
                    {"kind": "unsw_normal"},
                )
            if all(v is not None for v in (sttl, dbytes, rate)) and "Generic" in c2i:
                m_gen = (sttl >= 254) & (dbytes == 0) & (rate >= 50000.0)
                _register(
                    "R_UNSW_GEN", "Generic", m_gen,
                    "SI sttl >= 254 ET dbytes == 0 ET rate >= 50000 ALORS Generic (flood haute cadence)",
                    {"kind": "unsw_generic"},
                )
            if all(v is not None for v in (sttl, sbytes, dbytes)) and "Exploits" in c2i:
                m_exp = (sttl == 62) & (sbytes > 500) & (dbytes > 0)
                _register(
                    "R_UNSW_EXP", "Exploits", m_exp,
                    "SI sttl == 62 ET sbytes > 500 ET dbytes > 0 ALORS Exploits (charge utile asymétrique)",
                    {"kind": "unsw_exploits"},
                )

    def _eval_domain_rule(self, X: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
        kind = spec["kind"]
        if kind == "wsn_normal":
            return (self._col(X, "Is_CH") == 0) & (self._col(X, "ADV_S") == 0) & (self._col(X, "SCH_S") == 0)
        if kind == "wsn_blackhole":
            return (
                (self._col(X, "Is_CH") == 1)
                & (self._col(X, "ADV_S") == 1)
                & (self._col(X, "Data_Sent_To_BS") == 0)
                & (self._col(X, "DATA_R") > 0)
            )
        if kind == "wsn_flooding":
            return (self._col(X, "Is_CH") == 1) & (self._col(X, "ADV_S") >= 2)
        if kind == "wsn_grayhole":
            dr = self._col(X, "DATA_R")
            dbs = self._col(X, "Data_Sent_To_BS")
            return (self._col(X, "Is_CH") == 1) & (self._col(X, "ADV_S") == 1) & (dbs > 0) & (dr > 0) & (dbs < 0.65 * dr)
        if kind == "wsn_tdma":
            return (
                (self._col(X, "Is_CH") == 1)
                & (self._col(X, "ADV_S") <= 1)
                & (self._col(X, "SCH_S") >= spec["q_sch"])
                & (self._col(X, "DATA_R") == 0)
            )
        if kind == "cic_portscan":
            return (
                (self._col(X, "Flow Duration") <= spec["dur_hi"])
                & (self._col(X, "Total Fwd Packets") <= 2)
                & (self._col(X, "Fwd Packets Length Total") <= spec["len_hi"])
                & (self._col(X, "Flow Packets/s") >= 1000.0)
            )
        if kind == "cic_dos":
            return self._col(X, "Bwd Packet Length Std") > spec["q_bwd"]
        if kind == "cic_web":
            w = self._col(X, "Init Fwd Win Bytes")
            return (w >= spec["w_lo"]) & (w <= spec["w_hi"]) & (self._col(X, "PSH Flag Count") >= 1) & (self._col(X, "Flow Duration") > 1e5)
        if kind == "unsw_normal":
            dttl = self._col(X, "dttl")
            return (self._col(X, "sttl") <= 64) & (dttl > 0) & (dttl <= 64) & (self._col(X, "ct_state_ttl") == 0)
        if kind == "unsw_generic":
            return (self._col(X, "sttl") >= 254) & (self._col(X, "dbytes") == 0) & (self._col(X, "rate") >= 50000.0)
        if kind == "unsw_exploits":
            return (self._col(X, "sttl") == 62) & (self._col(X, "sbytes") > 500) & (self._col(X, "dbytes") > 0)
        return np.zeros(len(X), dtype=bool)

    def fit(self, X_tr_raw: np.ndarray, y_tr: np.ndarray) -> "DomainExpertRuleEngine":
        """Calibre la Couche 1 (règles protocole) et la Couche 2 (clauses symboliques) sur Train uniquement."""
        self._build_domain_rules(X_tr_raw, y_tr)

        # Couche 2 : ensemble compact de 3 arbres symboliques à profondeur contrôlée (interprétables & complémentaires)
        # - Arbre A : règles de haute précision (priorité réduction du FAR)
        # - Arbre B : règles équilibrées (sauvetage classes minoritaires : Worms, Web Attack, Backdoor, Analysis, Grayhole)
        # - Arbre C : règles fines sur sous-ensemble bootstrap (stabilisation de variance)
        self.symbolic_trees = []
        configs = [
            {"max_depth": 12, "min_samples_leaf": 10, "class_weight": None, "max_features": None, "rs": self.seed},
            {"max_depth": 10, "min_samples_leaf": 8, "class_weight": "balanced", "max_features": 0.8, "rs": self.seed + 1},
            {"max_depth": 14, "min_samples_leaf": 6, "class_weight": None, "max_features": 0.75, "rs": self.seed + 2},
        ]
        rng = np.random.RandomState(self.seed)
        n = len(X_tr_raw)
        for idx, cfg in enumerate(configs):
            if idx == 2 and n > 2000:
                boot_idx = rng.choice(n, size=n, replace=True)
                Xb, yb = X_tr_raw[boot_idx], y_tr[boot_idx]
            else:
                Xb, yb = X_tr_raw, y_tr
            dt = DecisionTreeClassifier(
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                class_weight=cfg["class_weight"],
                max_features=cfg["max_features"],
                random_state=cfg["rs"],
            )
            dt.fit(Xb, yb)
            self.symbolic_trees.append(dt)

        # Extrait un catalogue lisible de règles SI...ET...ALORS de haute précision depuis l'arbre A
        prefix = {"cicids2017": "R_CIC", "unsw_nb15": "R_UNSW", "wsn_ds": "R_WSN"}.get(self.dataset_name, "R_SYM")
        self.symbolic_catalog = _extract_tree_rules_text(
            self.symbolic_trees[0],
            self.feature_names,
            self.class_names,
            prefix=prefix,
            min_precision=0.85,
            min_support=15,
            max_rules=20,
        )
        self.calibrated = True
        return self

    def infer(self, X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Évalue les règles expertes sur X_raw et renvoie (P_rules, coverage, max_conf, triggered_rule_id)."""
        if not self.calibrated:
            raise RuntimeError("DomainExpertRuleEngine doit être calibré par fit() avant infer().")

        n = len(X_raw)
        C = self.n_classes

        # 1. Postérieur de la Couche 2 (clauses symboliques calibrées)
        # Pondération plus forte sur les arbres de précision (0.45, 0.20, 0.35)
        weights = (0.45, 0.20, 0.35)
        P_sym = np.zeros((n, C), dtype=np.float64)
        for w, dt in zip(weights, self.symbolic_trees):
            P_t = dt.predict_proba(X_raw)
            if P_t.shape[1] == C:
                P_sym += w * P_t
            else:
                full = np.zeros((n, C), dtype=np.float64)
                full[:, dt.classes_.astype(int)] = P_t
                P_sym += w * full

        # 2. Postérieur de la Couche 1 (règles protocole métier explicites)
        P_dom = np.zeros((n, C), dtype=np.float64)
        dom_hit = np.zeros(n, dtype=bool)
        dom_conf = np.zeros(n, dtype=np.float64)
        rid = np.full(n, "R_SYM_CLAUSE", dtype=object)

        for rule in self.domain_rules:
            m = self._eval_domain_rule(X_raw, rule["spec"])
            if not m.any():
                continue
            prec = float(rule["precision"])
            better = m & (prec > dom_conf)
            if better.any():
                c_idx = int(rule["cls_idx"])
                blk = np.full((int(better.sum()), C), (1.0 - prec) / max(C - 1, 1), dtype=np.float64)
                blk[:, c_idx] = prec
                P_dom[better] = blk
                dom_conf[better] = prec
                dom_hit[better] = True
                rid[better] = rule["id"]

        # Combinaison symbolique : priorité à la règle métier lorsque sa précision est élevée
        P_rules = P_sym.copy()
        if dom_hit.any():
            w_dom = np.clip(dom_conf[dom_hit], 0.5, 0.95)[:, None]
            P_rules[dom_hit] = w_dom * P_dom[dom_hit] + (1.0 - w_dom) * P_sym[dom_hit]

        # Normalisation stricte sur le simplexe
        P_rules = np.clip(P_rules, 1e-6, 1.0)
        P_rules /= P_rules.sum(axis=1, keepdims=True)

        max_conf = P_rules.max(axis=1)
        coverage = ((dom_hit) | (max_conf >= 0.70)).astype(np.float64)
        return P_rules, coverage, max_conf, rid

    def get_rules_summary(self) -> list[dict[str, Any]]:
        """Retourne toutes les règles métier + clauses symboliques de haute précision."""
        summary = [
            {
                "id": r["id"],
                "layer": "Protocole Métier",
                "class": r["cls_name"],
                "precision": r["precision"],
                "support": r["support"],
                "rule": r["description"],
            }
            for r in self.domain_rules
        ]
        summary.extend(
            {
                "id": r["id"],
                "layer": "Clause Symbolique",
                "class": r["cls_name"],
                "precision": r["precision"],
                "support": r["support"],
                "rule": f"SI {r['condition']} ALORS {r['cls_name']}",
            }
            for r in self.symbolic_catalog
        )
        return summary


class AdaptiveNeuroSymbolicFusion:
    """Fusion Adaptative Neuro-Symbolique entre CNN-LSTM et Règles Expertes.

    Apprend exclusivement sur l'ensemble de Validation :
      alpha(x) = sigmoid(beta_0 + beta_1*u_DL(x) + beta_2*u_Rules(x)
                         + beta_3*cov(x) + beta_4*agree(x) + beta_5*max(P_Rules(x)))
      S_hybride(x) = alpha(x) * P_DL(x) + (1 - alpha(x)) * P_Rules(x)
    """

    def __init__(self, n_classes: int, normal_idx: int = 0) -> None:
        self.n_classes = int(n_classes)
        self.normal_idx = int(normal_idx)
        self.beta = np.array([0.5, 1.0, -1.0, -0.5, 0.5, -0.5], dtype=np.float64)
        self.normal_bias: float = 1.0
        self.val_loss_: float = float("inf")

    def _context(
        self,
        P_dl: np.ndarray,
        P_rules: np.ndarray,
        cov: np.ndarray,
    ) -> np.ndarray:
        u_dl = _norm_entropy_confidence(P_dl)
        u_ru = _norm_entropy_confidence(P_rules)
        agree = (P_dl.argmax(axis=1) == P_rules.argmax(axis=1)).astype(np.float64) * cov
        max_ru = P_rules.max(axis=1)
        return np.column_stack([np.ones(len(P_dl)), u_dl, u_ru, cov, agree, max_ru])

    def alpha(self, P_dl: np.ndarray, P_rules: np.ndarray, cov: np.ndarray) -> np.ndarray:
        return sigmoid_sp(self._context(P_dl, P_rules, cov) @ self.beta)

    def fit(
        self,
        P_dl_va: np.ndarray,
        P_rules_va: np.ndarray,
        cov_va: np.ndarray,
        y_va: np.ndarray,
    ) -> "AdaptiveNeuroSymbolicFusion":
        """Optimise beta par L-BFGS-B sur Validation (NLL régularisée) puis calibre le seuil FAR."""
        G = self._context(P_dl_va, P_rules_va, cov_va)
        idx_rows = np.arange(len(y_va))

        def objective(beta: np.ndarray) -> float:
            a = sigmoid_sp(G @ beta)[:, None]
            S = a * P_dl_va + (1.0 - a) * P_rules_va
            nll = -float(np.mean(np.log(np.clip(S[idx_rows, y_va], 1e-9, 1.0))))
            return nll + 1e-3 * float(np.sum(beta ** 2))

        res = minimize(objective, self.beta, method="L-BFGS-B")
        self.beta = res.x.astype(np.float64)
        self.val_loss_ = float(res.fun)

        # Calibration douce du multiplicateur de la classe Normal sur Validation
        S_va, _ = self.fuse(P_dl_va, P_rules_va, cov_va)
        best_score = -1.0
        best_bias = 1.0
        is_norm = y_va == self.normal_idx
        for bias in (0.95, 1.00, 1.03, 1.06, 1.10):
            S_mod = S_va.copy()
            S_mod[:, self.normal_idx] *= bias
            pred = S_mod.argmax(axis=1)
            acc = float((pred == y_va).mean())
            far = float((pred[is_norm] != self.normal_idx).mean()) if is_norm.any() else 0.0
            # Objectif combiné : maximise Accuracy tout en réduisant le FAR sans sacrifier le DR
            score = acc - 0.05 * far
            if score > best_score:
                best_score = score
                best_bias = bias
        self.normal_bias = best_bias
        return self

    def fuse(
        self,
        P_dl: np.ndarray,
        P_rules: np.ndarray,
        cov: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        a = self.alpha(P_dl, P_rules, cov)
        S = a[:, None] * P_dl + (1.0 - a[:, None]) * P_rules
        return S, a

    def predict(
        self,
        P_dl: np.ndarray,
        P_rules: np.ndarray,
        cov: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retourne (y_pred, S_hybride, alpha)."""
        S, a = self.fuse(P_dl, P_rules, cov)
        S_adj = S.copy()
        S_adj[:, self.normal_idx] *= self.normal_bias
        S_adj /= np.clip(S_adj.sum(axis=1, keepdims=True), 1e-12, None)
        pred = S_adj.argmax(axis=1)
        return pred, S_adj, a
