"""Fusion adaptative neuro-symbolique, arbitrage et sérialisation."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit as sigmoid_sp

from cyberguard.datasets.schemas import DEFAULT_CFG


def norm_entropy_confidence(P: np.ndarray) -> np.ndarray:
    """Calcule la confiance normalisée 1 - H(P)/log(C) dans [0, 1]."""
    n_classes = P.shape[1]
    ent = -(P * np.log(np.clip(P, 1e-12, 1.0))).sum(axis=1) / np.log(n_classes)
    return 1.0 - ent


class AdaptiveFusion:
    """Apprend le poids adaptatif alpha = sigmoid(g . beta) et arbitre la décision finale."""

    def __init__(
        self,
        benign_idx: int,
        n_classes: int,
        alpha_prio_weight: float = DEFAULT_CFG["alpha_prio_weight"],
        prio_margin: float = DEFAULT_CFG["prio_margin"],
        susp_threshold: float = DEFAULT_CFG["susp_threshold"],
    ) -> None:
        self.beta = np.array([0.0, 1.0, -1.0, 0.5], dtype=float)
        self.b = int(benign_idx)
        self.C = int(n_classes)
        self.alpha_prio_weight = float(alpha_prio_weight)
        self.prio_margin = float(prio_margin)
        self.susp_threshold = float(susp_threshold)

    def _context_features(
        self,
        P_dl: np.ndarray,
        P_rules: np.ndarray,
        cov: np.ndarray,
        virt: np.ndarray | None = None,
    ) -> np.ndarray:
        g1 = norm_entropy_confidence(P_dl)
        g2 = cov.astype(float)
        agree = P_dl.argmax(axis=1) == P_rules.argmax(axis=1)
        if virt is not None and virt.any():
            agree = np.where(virt, P_dl.argmax(axis=1) != self.b, agree)
        g3 = agree.astype(float) * g2
        return np.column_stack([np.ones(len(P_dl)), g1, g2, g3])

    def alpha(
        self,
        P_dl: np.ndarray,
        P_rules: np.ndarray,
        cov: np.ndarray,
        virt: np.ndarray | None = None,
    ) -> np.ndarray:
        """Retourne le vecteur alpha dans (0, 1) pondérant la branche DL."""
        return sigmoid_sp(self._context_features(P_dl, P_rules, cov, virt) @ self.beta)

    def fuse(
        self,
        P_dl: np.ndarray,
        P_rules: np.ndarray,
        cov: np.ndarray,
        alpha: float | None = None,
        virt: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calcule la distribution fusionnée S = alpha * P_dl + (1 - alpha) * P_rules."""
        a = self.alpha(P_dl, P_rules, cov, virt) if alpha is None else np.full(len(P_dl), float(alpha))
        S = a[:, None] * P_dl + (1.0 - a[:, None]) * P_rules
        return S, a

    def fit(
        self,
        P_dl: np.ndarray,
        P_rules: np.ndarray,
        cov: np.ndarray,
        y: np.ndarray,
        virt: np.ndarray | None = None,
    ) -> Any:
        """Optimise beta sur l'ensemble de validation par minimisation L-BFGS-B."""
        G = self._context_features(P_dl, P_rules, cov, virt)

        def loss(beta: np.ndarray) -> float:
            a = sigmoid_sp(G @ beta)[:, None]
            S = a * P_dl + (1.0 - a) * P_rules
            nll = -np.mean(np.log(np.clip(S[np.arange(len(y)), y], 1e-9, 1.0)))
            return float(nll + 1e-3 * np.sum(beta ** 2))

        res = minimize(loss, self.beta, method="L-BFGS-B")
        self.beta = res.x.astype(float)
        return res

    def decide(
        self,
        P_dl: np.ndarray,
        P_rules: np.ndarray,
        cov: np.ndarray,
        wgt: np.ndarray,
        alpha: float | None = None,
        use_rules_priority: bool = True,
        use_suppression: bool = True,
        virt: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Produit (pred, S, alpha, status) avec arbitrage symbolique et filtrage FAR."""
        S, a = self.fuse(P_dl, P_rules, cov, alpha=alpha, virt=virt)
        pred = S.argmax(axis=1)
        n = len(pred)

        if use_rules_priority:
            sym = P_rules.argmax(axis=1)
            cond = (cov == 1) & (wgt >= self.alpha_prio_weight) & (sym != self.b)
            if virt is not None:
                cond &= ~virt
            sc_sym = S[np.arange(n), sym]
            sc_dl = S[np.arange(n), pred]
            take = cond & (pred != sym) & (sc_dl - sc_sym <= self.prio_margin)
            pred = np.where(take, sym, pred)

        status = np.where(pred == self.b, "benin", "alerte").astype(object)

        if use_suppression:
            conf = S[np.arange(n), pred]
            supp = (cov == 0) & (pred != self.b) & (conf < self.susp_threshold)
            status = np.where(supp, "suspect_non_confirme", status)
            pred = np.where(supp, self.b, pred)

        if virt is not None and virt.any():
            mask_virt_benign = virt & (pred == self.b)
            status = np.where(mask_virt_benign, "suspect_non_confirme", status)

        return pred, S, a, status

    def save(self, path: str) -> None:
        """Sauvegarde les paramètres appris (beta, seuils) au format JSON."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "benign_idx": self.b,
            "n_classes": self.C,
            "beta": [float(x) for x in self.beta],
            "alpha_prio_weight": self.alpha_prio_weight,
            "prio_margin": self.prio_margin,
            "susp_threshold": self.susp_threshold,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "AdaptiveFusion":
        """Recharge une instance AdaptiveFusion sauvegardée."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls(
            benign_idx=int(payload["benign_idx"]),
            n_classes=int(payload["n_classes"]),
            alpha_prio_weight=float(payload["alpha_prio_weight"]),
            prio_margin=float(payload["prio_margin"]),
            susp_threshold=float(payload["susp_threshold"]),
        )
        obj.beta = np.array(payload["beta"], dtype=float)
        return obj
