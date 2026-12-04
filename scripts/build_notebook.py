"""Construit le notebook scientifique et fonctionnel CyberGuard_IDS_Hybride_Scientifique.ipynb."""

from __future__ import annotations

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

Ce notebook exécutable sous **Google Colab** et **VS Code** (noyau `Python 3.12`) rassemble :
1. **Les fondements mathématiques** (CNN 1D, LSTM, Règles expertes `R0-R11`, Fusion adaptative $S_{\\text{final}}(y)$ et métriques IDS).
2. **Tous les résultats scientifiques vérifiables** obtenus sur les jeux de données réels **CICIDS2017** (`2 313 810` flux Parquet) et **UNSW-NB15** (`257 673` flux CSV), avec **le code Matplotlib complet exécuté dans chaque cellule** pour régénérer toutes les figures à chaque exécution (`Run All` / `Tout exécuter`).
3. **La démonstration complète de toutes les fonctionnalités du nouvel IDS hybride proposé** :
   - Rechargement sans `pickle` (`scaler.json`) et inférence temps réel ;
   - Surveillance réseau comportementale (`NetworkMonitor`, journaux Zeek `conn.log`) ;
   - Surveillance web HTTP indépendante (`WebMonitor`, SQLi/XSS/Traversal/Brute Force) ;
   - Attribution **MITRE ATT&CK** strictement justifiée, déduplication et aperçu de notification professionnelle (`AlertManager` / `EmailNotifier`) ;
   - Simulation isolée contrôlée (`lab/manage_lab.py`) en environnement temporaire sans exposition externe.

> **Compatibilité Google Colab & VS Code :** la première cellule détecte automatiquement Google Colab, clone le dépôt public GitHub (`Awono-237/Cyberguard`), installe les dépendances légères manquantes et recharge les modèles déjà entraînés (`models/cicids/` et `models/unsw/`). Passez `RUN_FULL_TRAINING = True` uniquement si vous disposez des datasets bruts dans `data/raw/` et souhaitez ré-entraîner de zéro.
""")

    code("""
%matplotlib inline

import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Evite qu'un proxy systeme n'intercepte le laboratoire local 127.0.0.1
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

# Support automatique Google Colab : clone le depot public si non present
REPO_URL = "https://github.com/Awono-237/Cyberguard.git"
if not (Path.cwd() / "cyberguard").exists():
    base_dir = Path("/content") if Path("/content").exists() else Path.cwd()
    colab_dir = base_dir / "Cyberguard"
    if not colab_dir.exists():
        print("Environnement autonome detecte : clonage du depot CyberGuard...")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(colab_dir)], check=True)
    os.chdir(colab_dir)

# Installe uniquement les paquets legers absents sur Colab (sans toucher TensorFlow deja present)
for mod_name, pip_name in [
    ("streamlit", "streamlit"),
    ("dotenv", "python-dotenv"),
    ("imblearn", "imbalanced-learn"),
    ("pyarrow", "pyarrow"),
    ("tensorflow", "tensorflow"),
]:
    try:
        __import__(mod_name)
    except ImportError:
        print(f"Installation de {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUN_FULL_TRAINING = False

from config.settings import CyberGuardSettings
from cyberguard.alerts import AlertManager, AlertStorage, EmailNotifier
from cyberguard.alerts.models import AlertRecord
from cyberguard.dashboard.resources import load_evaluation_artifacts
from cyberguard.datasets import generate_synthetic_dataset
from cyberguard.datasets.schemas import DEFAULT_CFG
from cyberguard.mitre import map_detection_to_mitre
from cyberguard.network import NetworkMonitor, parse_zeek_conn_log, zeek_to_canonical_flows
from cyberguard.pipeline import analyze_dataframe, load_pipeline, train_and_evaluate
from cyberguard.web import WebMonitor
from lab.manage_lab import cleanup_lab_outputs, run_isolated_simulation


def style_axis(ax, axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=axis, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)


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

Vérification des statistiques de nettoyage (`clean_flows`), de la séparation anti-fuite par blocs (`70 % Train / 10 % Validation / 20 % Test`), et tracé direct des figures de **distribution logarithmique des classes** et de **rééquilibrage SMOTE sur Train uniquement**.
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

benign_names = ("BENIGN", "Normal")
for ds_name, art in (("CICIDS2017", art_cicids), ("UNSW-NB15", art_unsw)):
    rep = art["report"]

    # Figure 1 : Distribution logarithmique des classes avant rééquilibrage
    items = sorted(rep["raw_class_counts"].items(), key=lambda kv: -kv[1])
    labels = [k for k, _ in items]
    values = [max(int(v), 1) for _, v in items]
    colors = ["#4A5568" if lbl in benign_names else "#4A7BA7" for lbl in labels]

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=120)
    bars = ax.bar(labels, values, color=colors, width=0.65)
    ax.set_yscale("log")
    style_axis(ax)
    ax.set_ylabel("Nombre de flux (échelle log)")
    ax.set_title(f"{ds_name} - Distribution avant rééquilibrage", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
        lbl.set_fontsize(8.5)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.12,
            f"{val:,}".replace(",", " "),
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=20,
        )
    ax.set_ylim(top=max(values) * 3.5)
    fig.tight_layout()
    plt.show()

    # Figure 2 : Comparaison Train avant et après rééquilibrage (SMOTE + Cap)
    class_names = list(art["per_class_df"].index)
    avant = rep["rebalance_stats"].get("avant", {})
    apres = rep["rebalance_stats"].get("apres", {})
    v_before = [max(int(avant.get(str(i), avant.get(i, 0))), 1) for i in range(len(class_names))]
    v_after = [max(int(apres.get(str(i), apres.get(i, 0))), 1) for i in range(len(class_names))]

    x = np.arange(len(class_names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=120)
    ax.bar(x - w / 2, v_before, width=w, label="Avant rééquilibrage (Train)", color="#64748B")
    ax.bar(x + w / 2, v_after, width=w, label="Après SMOTE / Cap (Train)", color="#1D4ED8")
    ax.set_yscale("log")
    style_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Fenêtres (échelle log)")
    ax.set_title(f"Effet du rééquilibrage sur Train uniquement - {ds_name}", fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()
""")

    md("""
## 3. Convergence, Courbes ROC/AUC, Matrices de Confusion & Réduction du FAR

Chaque graphique ci-dessous est directement généré par son code Matplotlib à partir des résultats mesurés sur les ensembles de test indépendants.
""")

    code("""
roc_palette = {
    "Hybride (CNN-LSTM + Règles)": ("#0F3D5E", 2.4, "-"),
    "CNN-LSTM seul": ("#3B7197", 1.9, "-"),
    "Fusion fixe (alpha=0.5)": ("#6B8E9B", 1.7, "--"),
    "Random Forest": ("#7A7463", 1.7, "-"),
    "Règles expertes seules": ("#475569", 1.5, "-."),
}

for ds_name, art in (("CICIDS2017", art_cicids), ("UNSW-NB15", art_unsw)):
    print(f"================ {ds_name} ================")
    rep = art["report"]
    cmp_df = art["comparison_df"]
    display(cmp_df.round(4))
    if rep.get("rf_baseline"):
        print("Random Forest baseline :", rep["rf_baseline"])

    # Figure 3 : Courbes d'apprentissage (Accuracy & Loss)
    history = art["model_meta"]["history"]
    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    epochs = np.arange(1, max(len(acc), len(loss)) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=120)
    if acc:
        ax1.plot(epochs[:len(acc)], acc, marker="o", markersize=3.5, label="Entraînement", color="#1E3A5F")
    if val_acc:
        ax1.plot(epochs[:len(val_acc)], val_acc, marker="o", markersize=3.5, label="Validation", color="#8B7E66")
    style_axis(ax1)
    ax1.set_title(f"Évolution de l'exactitude - {ds_name}", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Exactitude (accuracy)")
    ax1.legend(frameon=False)

    if loss:
        ax2.plot(epochs[:len(loss)], loss, marker="o", markersize=3.5, label="Entraînement", color="#1E3A5F")
    if val_loss:
        ax2.plot(epochs[:len(val_loss)], val_loss, marker="o", markersize=3.5, label="Validation", color="#8B7E66")
    style_axis(ax2)
    ax2.set_title(f"Évolution de la perte - {ds_name}", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Perte (entropie croisée)")
    ax2.legend(frameon=False)
    fig.tight_layout()
    plt.show()

    # Figure 4 : Courbes ROC moyennées macro et AUC
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=120)
    for name, curve in art["roc_curves"].items():
        fpr = curve.get("fpr", [0.0, 1.0])
        tpr = curve.get("tpr", [0.0, 1.0])
        auc_v = float(curve.get("auc", 0.5))
        color, lw, ls = roc_palette.get(name, ("#334155", 1.5, "-"))
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_v:.3f})", color=color, linewidth=lw, linestyle=ls)
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=1.1, color="#94A3B8", label="Aléatoire (AUC = 0.500)")
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.set_title(f"Courbes ROC moyennées et AUC - {ds_name}", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    plt.show()

    # Figure 5 : Matrice de confusion normalisée (%)
    cm_df = art["conf_mat_df"]
    mat = cm_df.to_numpy(dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm_pct = np.where(row_sums > 0, 100.0 * mat / np.maximum(row_sums, 1.0), 0.0)
    cm_labels = [str(c) for c in cm_df.index]
    n = len(cm_labels)

    fig, ax = plt.subplots(figsize=(max(6.2, 0.72 * n + 1.8), max(5.2, 0.62 * n + 1.5)), dpi=120)
    im = ax.imshow(norm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("% (ligne normalisée)")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(cm_labels, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(cm_labels, fontsize=8.5)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(f"Matrice de confusion normalisée (%) - Hybride {ds_name}", fontsize=11, fontweight="bold")
    for i in range(n):
        for j in range(n):
            val = norm_pct[i, j]
            if val >= 0.05 or i == j:
                txt_color = "white" if val > 52.0 else "#0F172A"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=7.5)
    fig.tight_layout()
    plt.show()

    # Figure 6 : Comparaison Exactitude et F1-score par modèle
    names = list(cmp_df.index)
    accs = [float(cmp_df.loc[m, "Accuracy"]) for m in names]
    f1s = [float(cmp_df.loc[m, "F1"]) for m in names]
    rf_baseline = rep.get("rf_baseline")
    if rf_baseline:
        names = ["Random Forest"] + names
        accs = [float(rf_baseline.get("Accuracy", 0.0))] + accs
        f1s = [float(rf_baseline.get("F1", 0.0))] + f1s
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=120)
    b1 = ax.bar(x - w / 2, accs, width=w, label="Exactitude (Accuracy %)", color="#1E3F66")
    b2 = ax.bar(x + w / 2, f1s, width=w, label="F1-score (%)", color="#6A8EAE")
    style_axis(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(max(0.0, min(accs + f1s) - 8.0), 104.0)
    ax.set_title(f"Exactitude & F1-score - {ds_name}", fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    plt.show()

    # Figure 7 : Réduction du FAR et décomposition
    m_names = list(cmp_df.index)
    fars = [float(cmp_df.loc[m, "FAR"]) for m in m_names]
    far_decomp = rep.get("far_decomposition_pct")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=120)
    bars1 = ax1.bar(m_names, fars, color=["#2563EB", "#94A3B8", "#0284C7", "#0F766E"][:len(m_names)], width=0.55)
    style_axis(ax1)
    ax1.set_ylabel("FAR (%)")
    ax1.set_title(f"Taux de fausses alertes (FAR) - {ds_name}", fontsize=10.5, fontweight="bold")
    ax1.tick_params(axis="x", rotation=18)
    for lbl in ax1.get_xticklabels():
        lbl.set_ha("right")
        lbl.set_fontsize(8)
    for bar, val in zip(bars1, fars):
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}%", ha="center", va="bottom", fontsize=8)
    if far_decomp:
        d_labels = list(far_decomp.keys())
        d_vals = [float(v) for v in far_decomp.values()]
        bars2 = ax2.barh(d_labels, d_vals, color="#0F766E", height=0.52)
        style_axis(ax2, axis="x")
        ax2.set_xlabel("Part de réduction (%)")
        ax2.set_xlim(0, 108)
        ax2.set_title("Contribution des mécanismes anti-FAR", fontsize=10.5, fontweight="bold")
        for bar, val in zip(bars2, d_vals):
            ax2.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "Aucune réduction additionnelle requise\\n(FAR déjà nul ou minimal)", ha="center", va="center")
    fig.tight_layout()
    plt.show()

    # Figure 8 : Precision, Rappel et F1 par classe
    pc_df = art["per_class_df"]
    df_s = pc_df.sort_values("F1 (%)", ascending=True)
    pc_labels = [str(idx) for idx in df_s.index]
    y = np.arange(len(pc_labels))
    h = 0.26
    fig, ax = plt.subplots(figsize=(8.0, max(4.2, 0.52 * len(pc_labels) + 1.3)), dpi=120)
    ax.barh(y + h, df_s["Precision (%)"].astype(float), height=h, label="Precision (%)", color="#1D4ED8")
    ax.barh(y, df_s["Rappel (%)"].astype(float), height=h, label="Rappel (%)", color="#0F766E")
    ax.barh(y - h, df_s["F1 (%)"].astype(float), height=h, label="F1-score (%)", color="#D97706")
    style_axis(ax, axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(pc_labels, fontsize=8.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Score (%)")
    ax.set_title(f"Precision, Rappel et F1 par classe - {ds_name}", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    plt.show()

    display(pc_df.round(2))
""")

    md("""
### Variables discriminantes sélectionnées par consensus (2/3)
""")

    code("""
for ds_name, art in (("CICIDS2017", art_cicids), ("UNSW-NB15", art_unsw)):
    fs_df = art["feature_selection_df"]
    sub = fs_df.head(15).iloc[::-1]
    labels = [str(f) for f in sub["feature"]]
    mi = sub["MI_norm"].fillna(0.0).astype(float).to_numpy()
    rf = sub["RF_imp"].fillna(0.0).astype(float).to_numpy()
    rf_norm = rf / max(float(rf.max()), 1e-9)
    votes = sub["votes"].fillna(0).astype(int).to_numpy()

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.2, max(4.5, 0.38 * len(labels) + 1.2)), dpi=120)
    ax.barh(y + h / 2, mi, height=h, label="Information Mutuelle (norm.)", color="#1E3F66")
    ax.barh(y - h / 2, rf_norm, height=h, label="Importance Random Forest (norm.)", color="#6A8EAE")
    style_axis(ax, axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lbl} ({v}/3)" for lbl, v in zip(labels, votes)], fontsize=8.5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Score d'importance normalisé [0, 1]")
    ax.set_title(f"Top 15 variables discriminantes - {ds_name}", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    plt.show()
""")

    md("""
## 4. Démonstration complète des fonctionnalités du nouvel IDS Hybride Intelligent

Cette section vérifie de manière exécutable toutes les briques opérationnelles de CyberGuard dans un environnement isolé :
1. **Inférence hybride temps réel sur échantillon CICIDS2017** et tracé de l'explicabilité $\\alpha$ ;
2. **Surveillance réseau comportementale** sur journaux **Zeek `conn.log`** ;
3. **Surveillance web HTTP indépendante (`WebMonitor`)** ;
4. **Mapping MITRE ATT&CK justifié, déduplication SQLite et format d'alerte professionnel** ;
5. **Laboratoire de simulation isolé (`run_isolated_simulation`)** avec graphique Matplotlib de synthèse S.O.C.
""")

    code("""
# 4.1 Inférence temps réel sur échantillon CICIDS2017 (réel BENIGN + DDoS si disponible, sinon généré)
ben_p = Path("data/raw/cicids2017/Benign-Monday-no-metadata.parquet")
ddos_p = Path("data/raw/cicids2017/DDoS-Friday-no-metadata.parquet")
if ben_p.exists() and ddos_p.exists():
    ben_sample = pd.read_parquet(ben_p).head(120)
    ddos_full = pd.read_parquet(ddos_p)
    ddos_sample = ddos_full[ddos_full["Label"] == "DDoS"].head(120)
    sample_df = pd.concat([ben_sample, ddos_sample], ignore_index=True).rename(columns={
        "Packet Length Min": "Min Packet Length",
        "Init Fwd Win Bytes": "Init_Win_bytes_forward",
        "Label": "label",
    })
    sample_df["label"] = sample_df["label"].replace({"Benign": "BENIGN"})
    sample_title = "Échantillon réel CICIDS2017 (BENIGN + DDoS)"
else:
    sample_df = generate_synthetic_dataset("cicids", n_total=240, seed=42)
    sample_title = "Échantillon CICIDS2017 (repli autonome)"

live_res = analyze_dataframe(sample_df, bundle_cicids)
print(f"Fenêtres analysées : {live_res['n_windows']} | Latence moyenne : {live_res['latency_ms_per_window']}")
preds_df = live_res["predictions_df"]
display(preds_df["prediction"].value_counts().to_frame("Fenêtres prédites"))
display(preds_df.tail(10))

# Figure : Distribution du poids adaptatif alpha et règles déclenchées
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=120)
alphas = preds_df["alpha"].astype(float).to_numpy()
ax1.hist(alphas, bins=15, range=(0.0, 1.0), color="#1D4ED8", edgecolor="white", alpha=0.88)
style_axis(ax1)
ax1.set_xlim(0.0, 1.0)
ax1.set_xlabel("Poids adaptatif alpha (0 = Règles, 1 = CNN-LSTM)")
ax1.set_ylabel("Nombre de fenêtres")
ax1.set_title(f"Arbitrage alpha - {sample_title}", fontsize=10.5, fontweight="bold")

rule_counts = (
    preds_df["regle_declenchee"]
    .fillna("Aucune")
    .replace("", "Aucune")
    .astype(str)
    .value_counts()
    .head(8)
    .iloc[::-1]
)
ax2.barh(rule_counts.index.tolist(), rule_counts.values.tolist(), color="#0F766E", height=0.58)
style_axis(ax2, axis="x")
ax2.set_xlabel("Nombre de fenêtres")
ax2.set_title("Règles expertes sollicitées", fontsize=10.5, fontweight="bold")
fig.tight_layout()
plt.show()
""")

    code("""
# 4.2 & 4.3 Surveillance réseau (Zeek conn.log) + Surveillance web HTTP + Laboratoire isolé
with tempfile.TemporaryDirectory() as tmp_dir:
    mgr = AlertManager(storage=AlertStorage(os.path.join(tmp_dir, "demo_alerts.db")), dedup_window_seconds=300)

    # A) Zeek conn.log simulé (bénin + PortScan + SSH-Patator + DoS)
    zeek_lines = [
        r"#separator \\x09",
        "#set_separator\\t,",
        "#empty_field\\t(empty)",
        "#unset_field\\t-",
        "#fields\\tts\\tuid\\tid.orig_h\\tid.orig_p\\tid.resp_h\\tid.resp_p\\tproto\\tservice\\tduration\\torig_bytes\\tresp_bytes\\tconn_state\\thistory\\torig_pkts\\tresp_pkts",
        "1700000000.0\\tb0\\t10.0.1.10\\t39001\\t10.0.0.10\\t443\\ttcp\\tssl\\t0.25\\t400\\t1200\\tSF\\tShADaf\\t4\\t4",
    ] + [
        f"170000000{i}.0\\tu{i}\\t10.0.0.50\\t4000{i}\\t10.0.0.10\\t{20 + i * 10}\\ttcp\\t-\\t0.01\\t0\\t0\\tS0\\tS\\t1\\t0"
        for i in range(7)
    ] + [
        f"170000001{i}.0\\tbf{i}\\t10.0.0.60\\t5000{i}\\t10.0.0.10\\t22\\ttcp\\tssh\\t0.10\\t120\\t80\\tREJ\\tSr\\t3\\t2"
        for i in range(6)
    ] + [
        "1700000020.0\\tdos1\\t10.0.0.70\\t60001\\t10.0.0.10\\t80\\ttcp\\thttp\\t0.50\\t2000000\\t1000\\tSF\\tShADaf\\t5000\\t10",
    ]
    zeek_canon = zeek_to_canonical_flows(parse_zeek_conn_log(zeek_lines))
    net_mon = NetworkMonitor(alert_manager=mgr)
    net_res = net_mon.analyze(zeek_canon, origin="surveillance_reseau", notify=False)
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
    stats = mgr.get_stats()
    print("Stats consolidées en base isolée :", stats)
    display(pd.DataFrame(mgr.list_alerts(limit=12))[["alert_id", "origin", "severity", "attack_type", "mitre_technique_id", "occurrence_count"]])

    # Figure : Synthese visuelle S.O.C de la demonstration
    by_sev = stats.get("by_severity", {})
    by_orig = stats.get("by_origin", {})
    sev_order = [s for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO") if s in by_sev]
    sev_colors = {"CRITICAL": "#DC2626", "HIGH": "#EA580C", "MEDIUM": "#D97706", "LOW": "#2563EB", "INFO": "#64748B"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=120)
    b_sev = ax1.bar(sev_order, [int(by_sev[s]) for s in sev_order], color=[sev_colors[s] for s in sev_order], width=0.55)
    style_axis(ax1)
    ax1.set_ylabel("Nombre d'alertes")
    ax1.set_title("Alertes par niveau de gravité (Démo)", fontsize=10.5, fontweight="bold")
    for bar in b_sev:
        val = int(bar.get_height())
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val}", ha="center", va="bottom", fontsize=9)

    orig_labels = list(by_orig.keys())
    orig_vals = [int(v) for v in by_orig.values()]
    b_orig = ax2.bar(orig_labels, orig_vals, color="#1D4ED8", width=0.52)
    style_axis(ax2)
    ax2.set_ylabel("Nombre de détections")
    ax2.set_title("Répartition des détections par origine (Démo)", fontsize=10.5, fontweight="bold")
    ax2.tick_params(axis="x", rotation=15)
    for bar in b_orig:
        val = int(bar.get_height())
        ax2.text(bar.get_x() + bar.get_width() / 2, val, f"{val}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    plt.show()

    # E) Aperçu du corps d'e-mail professionnel généré (sans envoi SMTP réel)
    first_alert_dict = mgr.list_alerts(limit=1)[0]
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
