"""Chargement mis en cache des ressources CyberGuard pour Streamlit."""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import streamlit as st

from cyberguard.alerts import AlertManager
from cyberguard.pipeline import PipelineBundle, load_pipeline


MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 Mo maximum


def validate_uploaded_bytes(raw_bytes: bytes, filename: str) -> tuple[bool, str]:
    """Valide un fichier importé (non vide, taille <= 50 Mo, absence d'octets nuls binaires)."""
    if not raw_bytes:
        return False, f"Le fichier '{filename}' est vide."
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return False, f"Le fichier '{filename}' dépasse la limite de sécurité (50 Mo)."
    if b"\x00" in raw_bytes[:4096]:
        return False, f"Le fichier '{filename}' semble être un binaire non pris en charge."
    return True, "OK"


@st.cache_resource(show_spinner="Chargement du moteur hybride CNN-LSTM + Règles...")
def get_pipeline_bundle(model_dir: str) -> tuple[PipelineBundle | None, str | None]:
    """Charge un PipelineBundle sauvegardé sans bloquer l'interface en cas d'erreur."""
    try:
        bundle = load_pipeline(model_dir)
        return bundle, None
    except Exception as exc:
        return None, f"Impossible de charger le modèle '{model_dir}' : {exc}"


def get_alert_manager() -> AlertManager:
    """Retourne une instance AlertManager connectée à SQLite."""
    return AlertManager()


def list_available_models(models_root: str = "models") -> list[str]:
    """Liste les sous-dossiers de modèles prêts (contenant dataset_artifacts.json)."""
    if not os.path.isdir(models_root):
        return []
    found = []
    for name in sorted(os.listdir(models_root)):
        full = os.path.join(models_root, name)
        if os.path.isdir(full) and os.path.exists(os.path.join(full, "dataset_artifacts.json")):
            found.append(name)
    return found


def load_evaluation_artifacts(model_dir: str) -> dict[str, Any]:
    """Charge les fichiers d'évaluation sauvegardés dans models/<dataset>/."""
    out: dict[str, Any] = {"report": None, "comparison_df": None, "per_class_df": None}
    rep_path = os.path.join(model_dir, "evaluation_report.json")
    cmp_path = os.path.join(model_dir, "evaluation_comparison.csv")
    pc_path = os.path.join(model_dir, "evaluation_per_class.csv")

    if os.path.exists(rep_path):
        with open(rep_path, "r", encoding="utf-8") as f:
            out["report"] = json.load(f)
    if os.path.exists(cmp_path):
        out["comparison_df"] = pd.read_csv(cmp_path, index_col=0)
    if os.path.exists(pc_path):
        out["per_class_df"] = pd.read_csv(pc_path, index_col=0)
    return out
