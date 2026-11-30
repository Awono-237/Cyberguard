"""Chargement mis en cache des ressources CyberGuard pour Streamlit."""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

import pandas as pd
import streamlit as st

from config.settings import CyberGuardSettings
from cyberguard.alerts import AlertManager
from cyberguard.pipeline import PipelineBundle, load_pipeline
from lab.manage_lab import is_docker_available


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


@st.cache_resource(show_spinner="Connexion à la base des alertes...")
def _get_cached_alert_manager(
    db_path: str,
    supabase_url: str,
    supabase_key_sig: str,
    force_sb: bool,
) -> AlertManager:
    return AlertManager()


def get_alert_manager() -> AlertManager:
    """Retourne une instance AlertManager mise en cache (évite les reconnexions à chaque clic)."""
    settings = CyberGuardSettings.from_env()
    key_sig = hashlib.sha256(settings.supabase.key.encode("utf-8")).hexdigest()[:12] if settings.supabase.key else ""
    force_sb = os.getenv("CYBERGUARD_USE_SUPABASE", "").strip().lower() == "true"
    return _get_cached_alert_manager(
        os.path.normpath(settings.alerts_db_path),
        settings.supabase.url,
        key_sig,
        force_sb,
    )


def compute_stats_from_records(alerts: list[dict[str, Any]], runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule les statistiques agrégées en mémoire à partir des listes déjà chargées."""
    by_sev: dict[str, int] = {}
    by_orig: dict[str, int] = {}
    by_type: dict[str, int] = {}
    for a in alerts:
        sev = str(a.get("severity", "INFO"))
        orig = str(a.get("origin", "inconnu"))
        atype = str(a.get("attack_type", "inconnu"))
        by_sev[sev] = by_sev.get(sev, 0) + 1
        by_orig[orig] = by_orig.get(orig, 0) + 1
        by_type[atype] = by_type.get(atype, 0) + 1
    return {
        "total_alerts": len(alerts),
        "total_events_analyzed": sum(int(r.get("events_count", 0)) for r in runs),
        "by_severity": by_sev,
        "by_origin": by_orig,
        "by_attack_type": by_type,
    }


def get_ui_snapshot(alert_manager: AlertManager, ttl_seconds: float = 15.0) -> dict[str, Any]:
    """Met en cache court (session_state) alertes, runs, stats et destinataires par onglet."""
    cache_key = "_cg_ui_snapshot"
    mgr_id = id(alert_manager)
    now = time.monotonic()
    snap = st.session_state.get(cache_key)
    if (
        isinstance(snap, dict)
        and snap.get("mgr_id") == mgr_id
        and (now - float(snap.get("ts", 0.0))) < ttl_seconds
    ):
        return snap

    alerts = alert_manager.list_alerts(limit=500)
    runs = alert_manager.list_analysis_runs(limit=100)
    stats = compute_stats_from_records(alerts, runs)
    recipients = alert_manager.get_email_recipients()
    snap = {
        "mgr_id": mgr_id,
        "ts": now,
        "alerts": alerts,
        "runs": runs,
        "stats": stats,
        "recipients": recipients,
    }
    st.session_state[cache_key] = snap
    return snap


def get_cached_notifications(alert_manager: AlertManager, limit: int = 500, ttl_seconds: float = 15.0) -> list[dict[str, Any]]:
    cache_key = "_cg_ui_notifications"
    mgr_id = id(alert_manager)
    now = time.monotonic()
    entry = st.session_state.get(cache_key)
    if isinstance(entry, dict) and entry.get("mgr_id") == mgr_id and (now - float(entry.get("ts", 0.0))) < ttl_seconds:
        return entry["items"]
    items = alert_manager.list_notifications(limit=limit)
    st.session_state[cache_key] = {"mgr_id": mgr_id, "ts": now, "items": items}
    return items


def invalidate_ui_cache() -> None:
    """Invalide le cache UI immédiatement après toute écriture (alerte, destinataire, simulation)."""
    st.session_state.pop("_cg_ui_snapshot", None)
    st.session_state.pop("_cg_ui_notifications", None)


@st.cache_data(ttl=30, show_spinner=False)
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


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_docker_status() -> tuple[bool, str]:
    """Vérifie l'état de Docker avec mise en cache pour éviter les appels sous-processus répétés."""
    return is_docker_available()


@st.cache_data(ttl=60, show_spinner=False)
def load_evaluation_artifacts(model_dir: str) -> dict[str, Any]:
    """Charge les fichiers d'évaluation, règles, variables et courbes sauvegardés dans models/<dataset>/."""
    out: dict[str, Any] = {
        "report": None,
        "comparison_df": None,
        "per_class_df": None,
        "conf_mat_df": None,
        "roc_curves": None,
        "model_meta": None,
        "feature_selection_df": None,
        "rules_calibrated": None,
        "fusion_params": None,
    }
    rep_path = os.path.join(model_dir, "evaluation_report.json")
    cmp_path = os.path.join(model_dir, "evaluation_comparison.csv")
    pc_path = os.path.join(model_dir, "evaluation_per_class.csv")
    cm_path = os.path.join(model_dir, "evaluation_confusion_matrix_hybrid.csv")
    roc_path = os.path.join(model_dir, "evaluation_roc_curves.json")
    meta_path = os.path.join(model_dir, "cnn_lstm_meta.json")
    fs_path = os.path.join(model_dir, "feature_selection.csv")
    rules_path = os.path.join(model_dir, "rules_calibrated.json")
    fusion_path = os.path.join(model_dir, "fusion_params.json")

    if os.path.exists(rep_path):
        with open(rep_path, "r", encoding="utf-8") as f:
            out["report"] = json.load(f)
    if os.path.exists(cmp_path):
        out["comparison_df"] = pd.read_csv(cmp_path, index_col=0)
    if os.path.exists(pc_path):
        out["per_class_df"] = pd.read_csv(pc_path, index_col=0)
    if os.path.exists(cm_path):
        out["conf_mat_df"] = pd.read_csv(cm_path, index_col=0)
    if os.path.exists(roc_path):
        with open(roc_path, "r", encoding="utf-8") as f:
            out["roc_curves"] = json.load(f)
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            out["model_meta"] = json.load(f)
    if os.path.exists(fs_path):
        out["feature_selection_df"] = pd.read_csv(fs_path)
    if os.path.exists(rules_path):
        with open(rules_path, "r", encoding="utf-8") as f:
            out["rules_calibrated"] = json.load(f)
    if os.path.exists(fusion_path):
        with open(fusion_path, "r", encoding="utf-8") as f:
            out["fusion_params"] = json.load(f)
    return out
