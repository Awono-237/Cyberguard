"""Construit le notebook scientifique et fonctionnel CyberGuard_IDS_Hybride_Scientifique.ipynb."""

from __future__ import annotations

import os
from pathlib import Path

import nbformat as nbf


def build_notebook(output_path: str = "CyberGuard_IDS_Hybride_Scientifique.ipynb") -> Path:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3.12 (CyberGuard .venv)",
        "language": "python",
        "name": "cyberguard-venv",
    }
    nb["metadata"]["language_info"] = {"name": "python", "version": "3.12.4"}

    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

    md("""
# CyberGuard - Notebook Scientifique & Démonstration de l'IDS Hybride Intelligent

Ce notebook exécutable sous **VS Code** (noyau `Python 3.12 (CyberGuard .venv)`) rassemble :
1. **Les fondements mathématiques** (CNN 1D, LSTM, Règles expertes `R0-R11`, Fusion adaptative $S_{\\text{final}}(y)$ et métriques IDS).
2. **Tous les résultats scientifiques vérifiables** obtenus sur les jeux de données réels **CICIDS2017** (`2 313 810` flux Parquet) et **UNSW-NB15** (`257 673` flux CSV), avec **graphiques Matplotlib intégrés**.
3. **La démonstration complète de toutes les fonctionnalités du nouvel IDS hybride proposé** :
   - Rechargement sans `pickle` (`scaler.json`) et inférence temps réel sur trafic réel CICIDS2017 ;
   - Surveillance réseau comportementale (`NetworkMonitor`, journaux Zeek `conn.log`) ;
   - Surveillance web HTTP indépendante (`WebMonitor`, SQLi/XSS/Traversal/Brute Force) ;
   - Attribution **MITRE ATT&CK** strictement justifiée, déduplication et aperçu de notification professionnelle (`AlertManager` / `EmailNotifier`) ;
   - Simulation isolée contrôlée (`lab/manage_lab.py`) en environnement temporaire sans exposition externe.

> **Option de ré-entraînement complet :** par défaut (`RUN_FULL_TRAINING = False`), le notebook recharge instantanément les artefacts et rapports réels déjà évalués dans `models/cicids/` et `models/unsw/`. Passez `RUN_FULL_TRAINING = True` si vous souhaitez ré-exécuter l'entraînement complet sur CPU.
""")

    code("""
import importlib.metadata
from io import BytesIO
import json
import os
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

def show_fig(fig):
    # Affiche proprement une figure Matplotlib dans Jupyter/VS Code même sous backend Agg
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buf.getvalue()))

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUN_FULL_TRAINING = False

from config.settings import CyberGuardSettings
from cyberguard.ai import HybridDeepClassifier
from cyberguard.alerts import AlertManager, AlertStorage, EmailNotifier
from cyberguard.dashboard.charts import (
    plot_accuracy_f1_comparison,
    plot_class_distribution_log,
    plot_confusion_matrix_normalized,
    plot_far_reduction,
    plot_live_hybrid_explainability,
    plot_per_class_prf1,
    plot_rebalancing_before_after,
    plot_roc_curves,
    plot_top_features_importance,
    plot_training_curves,
)
from cyberguard.dashboard.resources import load_evaluation_artifacts
from cyberguard.datasets.schemas import DEFAULT_CFG
from cyberguard.mitre import map_detection_to_mitre
from cyberguard.network import NetworkMonitor
from cyberguard.pipeline import analyze_dataframe, load_pipeline, train_and_evaluate
from cyberguard.web import WebMonitor
from lab.manage_lab import cleanup_lab_outputs, run_isolated_simulation

pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "tensorflow", "keras", "imbalanced-learn", "matplotlib", "pyarrow", "streamlit"]
env_rows = [{"Composant": "python", "Version": sys.version.split()[0]}]
for p in pkgs:
    try:
        env_rows.append({"Composant": p, "Version": importlib.metadata.version(p)})
    except importlib.metadata.PackageNotFoundError:
        env_rows.append({"Composant": p, "Version": "absent"})

display(pd.DataFrame(env_rows))
print("Configuration DEFAULT_CFG :", json.dumps(DEFAULT_CFG, indent=2, ensure_ascii=False))
""")

    md("""
## 1. Formulation mathématique de l'IDS Hybride Intelligent

### 1.1 Branche connexionniste : CNN 1D + LSTM
* **Convolution 1D** (extraction de motifs locaux intra-flux) :
$$y_{i,j} = \\sigma\\!\\left(\\sum_{k=0}^{K-1} w_k \\cdot x_{i+k, j} + b\\right)$$
* **Cellule LSTM** (corrélation temporelle sur fenêtres glissantes intra-blocs $W = 10$) :
$$f_t = \\sigma(W_f \\cdot [h_{t-1}, x_t] + b_f), \\quad i_t = \\sigma(W_i \\cdot [h_{t-1}, x_t] + b_i), \\quad \\tilde{c}_t = \\tanh(W_c \\cdot [h_{t-1}, x_t] + b_c)$$
$$c_t = f_t \\otimes c_{t-1} + i_t \\otimes \\tilde{c}_t, \\quad o_t = \\sigma(W_o \\cdot [h_{t-1}, x_t] + b_o), \\quad h_t = o_t \\otimes \\tanh(c_t)$$

### 1.2 Fusion adaptative neuro-symbolique (`AdaptiveFusion`)
$$S_{\\text{final}}(y) = \\alpha \\cdot p_{DL}(y \\mid x) + (1 - \\alpha) \\cdot p_{\\text{règles}}(y \\mid x), \\qquad \\alpha = \\sigma\\!\\left(\\beta_0 + \\sum_{k=1}^{3} \\beta_k g_k\\right)$$
avec $g_1 = 1 - H(p_{DL})/\\log C$ (confiance du réseau), $g_2 \\in \\{0, 1\\}$ (couverture d'une règle experte), et $g_3 = g_2 \\cdot \\mathbf{1}[\\arg\\max p_{DL} = \\arg\\max p_{\\text{règles}}]$.

### 1.3 Métriques d'évaluation
$$\\text{Accuracy} = \\frac{VP + VN}{VP + VN + FP + FN}, \\quad \\text{Precision} = \\frac{VP}{VP + FP}, \\quad \\text{Recall} = \\frac{VP}{VP + FN}, \\quad F_1 = 2\\cdot\\frac{\\text{Precision}\\cdot\\text{Recall}}{\\text{Precision}+\\text{Recall}}$$
$$\\text{FAR} = \\frac{FP}{FP + VN} \\times 100\\,\\%, \\qquad \\text{FNR} = \\frac{FN}{FN + VP} \\times 100\\,\\%$$
""")

    code("""
if RUN_FULL_TRAINING:
    train_and_evaluate(dataset="unsw", data_path="data/raw/unsw_nb15", epochs=60, seed=42)
    train_and_evaluate(dataset="cicids", data_path="data/raw/cicids2017", epochs=60, seed=42)

art_cicids = load_evaluation_artifacts("models/cicids")
art_unsw = load_evaluation_artifacts("models/unsw")

bundle_cicids = load_pipeline("models/cicids")
print("=== Architecture CNN-LSTM chargée (CICIDS2017) ===")
bundle_cicids.model.model.summary()

for ds_name, art in (("CICIDS2017", art_cicids), ("UNSW-NB15", art_unsw)):
    rep = art["report"]
    fp = art["fusion_params"]
    print(f"\\n--- {ds_name} | synthetic_mode={rep['synthetic_mode']} | beta={fp['beta']} ---")
    rules_df = pd.DataFrame([
        {"ID": r["id"], "Classe": r["cls_name"], "Poids": r["w"], "Conditions": r.get("text") or r.get("conds", "")}
        for r in art["rules_calibrated"]["rules"]
    ])
    display(rules_df)
""")

    md("""
## 2. Préparation des données réelles (CICIDS2017 & UNSW-NB15)

Vérification des statistiques de nettoyage (`clean_flows`), de la séparation anti-fuite par blocs (`70 % Train / 10 % Validation / 20 % Test`), et de la **distribution des classes à l'échelle logarithmique avant et après rééquilibrage (SMOTE sur Train uniquement)**.
""")

    code("""
prep_rows = []
for ds_name, art in (("CICIDS2017", art_cicids), ("UNSW-NB15", art_unsw)):
    rep = art["report"]
    cs = rep["clean_stats"]
    sp = rep["split_rows"]
    wn = rep["windows"]
    prep_rows.append({
        "Dataset": ds_name,
        "Mode synthétique": rep["synthetic_mode"],
        "Lignes initiales": cs["lignes_initiales"],
        "NaN / ±Inf": cs["lignes_nan_inf"],
        "Doublons supprimés": cs["doublons"],
        "Lignes finales": cs["lignes_finales"],
        "Train (lignes)": sp["train"],
        "Val (lignes)": sp["val"],
        "Test (lignes)": sp["test"],
        "Fenêtres Train brut": wn["train_raw"],
        "Fenêtres Train SMOTE": wn["train_bal"],
        "Fenêtres Val": wn["val"],
        "Fenêtres Test": wn["test"],
        "Pureté blocs Train (%)": round(100.0 * rep["pure_tr_ratio"], 2),
    })
display(pd.DataFrame(prep_rows))

for ds_name, art in (("CICIDS2017", art_cicids), ("UNSW-NB15", art_unsw)):
    rep = art["report"]
    fig1 = plot_class_distribution_log(rep["raw_class_counts"], f"{ds_name} - Distribution avant rééquilibrage")
    show_fig(fig1)

    fig2 = plot_rebalancing_before_after(rep["rebalance_stats"], list(art["per_class_df"].index))
    show_fig(fig2)
""")

    md("""
## 3. Convergence, Courbes ROC/AUC, Matrices de Confusion & Réduction du FAR

Tous les graphiques ci-dessous sont générés par **Matplotlib** à partir des résultats mesurés sur les ensembles de test indépendants.
""")

    code("""
for ds_name, art in (("CICIDS2017", art_cicids), ("UNSW-NB15", art_unsw)):
    print(f"================ {ds_name} ================")
    rep = art["report"]
    cmp_df = art["comparison_df"]
    display(cmp_df.round(4))
    if rep.get("rf_baseline"):
        print("Random Forest baseline :", rep["rf_baseline"])

    fig_hist = plot_training_curves(art["model_meta"]["history"], ds_name)
    show_fig(fig_hist)

    fig_roc = plot_roc_curves(art["roc_curves"], f"Courbes ROC moyennées et AUC - {ds_name}")
    show_fig(fig_roc)

    fig_cm = plot_confusion_matrix_normalized(art["conf_mat_df"], f"Matrice de confusion normalisée (%) - Hybride {ds_name}")
    show_fig(fig_cm)

    fig_acc = plot_accuracy_f1_comparison(cmp_df, f"Exactitude & F1-score - {ds_name}", rf_baseline=rep.get("rf_baseline"))
    show_fig(fig_acc)

    fig_far = plot_far_reduction(cmp_df, rep.get("far_decomposition_pct"), ds_name)
    show_fig(fig_far)

    fig_prf = plot_per_class_prf1(art["per_class_df"], f"Precision, Rappel et F1 par classe - {ds_name}")
    show_fig(fig_prf)

    display(art["per_class_df"].round(2))
""")

    md("""
### Variables discriminantes sélectionnées par consensus (2/3)
""")

    code("""
for ds_name, art in (("CICIDS2017", art_cicids), ("UNSW-NB15", art_unsw)):
    fig_fs = plot_top_features_importance(art["feature_selection_df"], f"Top 15 variables discriminantes - {ds_name}")
    show_fig(fig_fs)
""")

    md("""
## 4. Démonstration complète des fonctionnalités du nouvel IDS Hybride Intelligent

Cette section vérifie de manière exécutable toutes les briques opérationnelles de CyberGuard dans un environnement isolé :
1. **Inférence hybride temps réel sur trafic réel CICIDS2017** (`.parquet`) et explicabilité $\\alpha$ ;
2. **Surveillance réseau comportementale** sur journaux **Zeek `conn.log`** ;
3. **Surveillance web HTTP indépendante (`WebMonitor`)** ;
4. **Mapping MITRE ATT&CK justifié, déduplication SQLite et format d'alerte professionnel** ;
5. **Laboratoire de simulation isolé (`run_isolated_simulation`)**.
""")

    code("""
# 4.1 Inférence réelle sur échantillon CICIDS2017 (Benign + DDoS)
ben_sample = pd.read_parquet("data/raw/cicids2017/Benign-Monday-no-metadata.parquet").head(120)
ddos_sample = pd.read_parquet("data/raw/cicids2017/DDoS-Friday-no-metadata.parquet").tail(120)
real_sample = pd.concat([ben_sample, ddos_sample], ignore_index=True)
real_sample = real_sample.rename(columns={
    "Packet Length Min": "Min Packet Length",
    "Init Fwd Win Bytes": "Init_Win_bytes_forward",
    "Label": "label",
})
real_sample["label"] = real_sample["label"].replace({"Benign": "BENIGN"})

live_res = analyze_dataframe(real_sample, bundle_cicids)
print(f"Fenêtres analysées : {live_res['n_windows']} | Latence moyenne : {live_res['latency_ms_per_window']}")
preds_df = live_res["predictions_df"]
display(preds_df["prediction"].value_counts().to_frame("Fenêtres prédites"))
display(preds_df.tail(10))

fig_live = plot_live_hybrid_explainability(preds_df, "Échantillon réel CICIDS2017")
show_fig(fig_live)
""")

    code("""
# 4.2 & 4.3 Surveillance réseau (Zeek conn.log) + Surveillance web HTTP indépendante
with tempfile.TemporaryDirectory() as tmp_dir:
    mgr = AlertManager(storage=AlertStorage(os.path.join(tmp_dir, "demo_alerts.db")), dedup_window_seconds=300)

    # A) Zeek conn.log simulé (bénin + PortScan + Brute Force)
    zeek_lines = [
        "#separator \\x09",
        "#fields\\tts\\tid.orig_h\\tid.resp_h\\tid.resp_p\\tproto\\tduration\\torig_bytes\\tresp_bytes\\tconn_state\\torig_pkts",
        "1700000001.0\\t10.0.1.10\\t10.0.2.20\\t443\\ttcp\\t0.25\\t400\\t1200\\tSF\\t4",
    ] + [
        f"170000000{i}.0\\t10.0.9.99\\t10.0.2.20\\t{200 + i}\\ttcp\\t0.01\\t60\\t0\\tS0\\t1"
        for i in range(2, 10)
    ] + [
        f"170000001{i}.0\\t10.0.8.88\\t10.0.2.20\\t22\\ttcp\\t0.05\\t120\\t40\\tREJ\\t3"
        for i in range(1, 7)
    ]
    net_mon = NetworkMonitor(alert_manager=mgr)
    net_res = net_mon.analyze(zeek_lines, origin="surveillance_reseau", fmt="zeek", notify=False)
    print(f"Zeek NetworkMonitor : {net_res['n_flows']} flux -> {net_res['total_detections']} détections comportementales")
    display(pd.DataFrame(net_res["behavioral_detections"]))

    # B) WebMonitor HTTP indépendant (SQLi évasif, XSS, Path Traversal, Brute Force HTTP)
    http_events = [
        {"src_ip": "192.168.10.5", "method": "GET", "path": "/index.html", "status_code": 200},
        {"src_ip": "192.168.10.20", "method": "GET", "path": "/search", "query": "q=1/**/UNION/**/SELECT/**/1,2", "status_code": 500},
        {"src_ip": "192.168.10.21", "method": "GET", "path": "/comment", "query": "msg=<script>alert(1)</script>", "status_code": 200},
        {"src_ip": "192.168.10.22", "method": "GET", "path": "/dl", "query": "f=../../etc/passwd", "status_code": 403},
    ] + [
        {"src_ip": "192.168.10.23", "method": "POST", "path": "/login", "status_code": 401}
        for _ in range(6)
    ]
    web_mon = WebMonitor(alert_manager=mgr)
    web_res = web_mon.analyze(http_events, origin="surveillance_web", notify=False)
    print(f"WebMonitor : {web_res['n_requests']} requêtes -> {web_res['total_detections']} détections HTTP")
    display(pd.DataFrame(web_res["detections"]))

    # C) Preuve de déduplication & refus d'attribution MITRE sans preuve suffisante
    dup = mgr.process_detection(
        origin="surveillance_web",
        attack_type="SQL Injection",
        confidence=0.95,
        description="Deuxième tentative SQLi identique dans la fenêtre 300s",
        src_ip="192.168.10.20",
        endpoint="/search",
        evidence={"matched_patterns": ["union_select"]},
        notify=False,
    )
    print("Déduplication testée :", dup)
    mitre_no_proof = map_detection_to_mitre("PortScan", "surveillance_reseau", evidence={})
    print("MITRE sans preuve technique :", mitre_no_proof)

    # D) Simulation isolée du laboratoire (mode 127.0.0.1 sécurisé)
    sim_res = run_isolated_simulation(
        mgr,
        bundle=bundle_cicids,
        scenarios=("network", "web"),
        output_dir=os.path.join(tmp_dir, "lab_out"),
        notify=False,
        prefer_docker=False,
    )
    print("Simulation isolée terminée :", sim_res["mode"])
    print("Stats consolidées en base isolée :", mgr.get_stats())
    display(pd.DataFrame(mgr.list_alerts(limit=12))[["alert_id", "origin", "severity", "attack_type", "mitre_technique_id", "occurrence_count"]])

    # E) Aperçu du corps d'e-mail professionnel généré (sans envoi SMTP réel)
    first_alert_dict = mgr.list_alerts(limit=1)[0]
    from cyberguard.alerts.models import AlertRecord
    rec = AlertRecord(
        origin=first_alert_dict["origin"],
        attack_type=first_alert_dict["attack_type"],
        severity=first_alert_dict["severity"],
        confidence=first_alert_dict["confidence"],
        description=first_alert_dict["description"],
        src_ip=first_alert_dict.get("src_ip"),
        endpoint=first_alert_dict.get("endpoint"),
        rule_id=first_alert_dict.get("rule_id"),
        mitre_tactic_id=first_alert_dict.get("mitre_tactic_id"),
        mitre_tactic_name=first_alert_dict.get("mitre_tactic_name"),
        mitre_technique_id=first_alert_dict.get("mitre_technique_id"),
        mitre_technique_name=first_alert_dict.get("mitre_technique_name"),
        mitre_justification=first_alert_dict.get("mitre_justification"),
        evidence=first_alert_dict.get("evidence", {}),
    )
    notifier = EmailNotifier(CyberGuardSettings.from_env().smtp)
    print("\\n--- Aperçu de l'e-mail S.O.C généré ---")
    print(notifier._format_body(rec))
    cleanup_lab_outputs(os.path.join(tmp_dir, "lab_out"))
""")

    nb["cells"] = cells
    out = Path(output_path)
    with open(out, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return out


if __name__ == "__main__":
    p = build_notebook()
    print(f"Notebook généré : {p.resolve()}")
