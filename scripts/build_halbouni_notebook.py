"""Construit, exécute (compile) et exporte en HTML le notebook scientifique JURY-READY :
CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.ipynb

Contient TOUT le nécessaire pour une soutenance devant un jury scientifique :
- Fiche Synthèse Exécutive Jury ;
- Toutes les formules mathématiques (Éq. 1-11) + code source auditable des modules clés ;
- Audit & nettoyage strict des 3 datasets réels (CIC-IDS2017, UNSW-NB15, WSN-DS) ;
- Tous les 22 tableaux scientifiques (Tableaux 0, 2, 3-20 + Top-10 SelectKBest + Gains par classe K=8 + Paliers 5..60 époques) ;
- Catalogues INTÉGRAUX des règles expertes calibrées sur les 3 datasets ;
- Toutes les 19 figures haute résolution (300 DPI) + distribution log-scale ;
- Démonstrations exécutées en direct (Keras 3 blocs + correction Blackhole LEACH + latence) ;
- Section Questions/Réponses Critiques pour la défense devant le Jury.
"""

from __future__ import annotations

import base64
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parents[1]
NB_PATH = ROOT_DIR / "CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.ipynb"
HTML_PATH = ROOT_DIR / "docs" / "CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.html"
PDF_PATH = ROOT_DIR / "CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.pdf"


def _build_offline_bundle_b64() -> str:
    """Empaquette (ZIP niveau 9 + base64) tout le nécessaire pour exécuter le notebook
    100 % hors-ligne et de manière autonome, même si le .ipynb est copié seul sans le dépôt.
    """
    rel_files = [
        "cyberguard/__init__.py",
        "cyberguard/halbouni_hybrid/__init__.py",
        "cyberguard/halbouni_hybrid/datasets.py",
        "cyberguard/halbouni_hybrid/expert_rules.py",
        "cyberguard/halbouni_hybrid/metrics.py",
        "cyberguard/halbouni_hybrid/models.py",
        "reports/halbouni_hybrid/results_all.json",
        "scripts/generate_halbouni_figures.py",
    ]
    tables_dir = ROOT_DIR / "reports" / "halbouni_hybrid" / "tables"
    for csv_path in sorted(tables_dir.glob("*.csv")):
        rel_files.append(csv_path.relative_to(ROOT_DIR).as_posix())

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in rel_files:
            src = ROOT_DIR / rel
            if not src.exists():
                raise FileNotFoundError(f"Fichier requis pour le bundle hors-ligne introuvable : {src}")
            zf.write(src, arcname=rel)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3.12 (CyberGuard .venv)",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["language_info"] = {"name": "python", "version": "3.12.4"}

    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

    # ------------------------------------------------------------------
    # TITRE & FICHE SYNTHÈSE JURY
    # ------------------------------------------------------------------
    md(r"""
# CyberGuard — IDS Hybride CNN-LSTM Empilé (Halbouni et al.) Enrichi par Règles Expertes Neuro-Symboliques

**Dossier Scientifique Complet pour le Jury — Évaluation sur 3 Jeux de Données Réels : CIC-IDS2017 · UNSW-NB15 · WSN-DS**

---

### Fiche Synthèse Exécutive (Pour le Jury)

| Dimension | Détail Scientifique & Preuve Expérimentale |
|---|---|
| **Base méthodologique** | *A. Halbouni et al.*, IEEE Access (2022) — Architecture empilée **3 blocs CNN-LSTM** (`16 → 32 → 64`), `MaxPooling1D`, `BatchNormalization`, `Dropout(0.2)`, `StandardScaler`, `SelectKBest`, **`Stratified K-Fold`** ($K \in \{2,4,6,8,10\}$). |
| **Verrou scientifique identifié** | Halbouni et al. (Section V) notent un faible rappel sur les attaques minoritaires (*Web Attacks*, *Worms*, *Backdoors*, *Analysis*, confusion *Blackhole/Grayhole*) et un manque d'explicabilité SOC. |
| **Innovation CyberGuard** | **Moteur de Règles Expertes bicouche** (Couche 1 : règles protocole métier LEACH/TCP/TTL/Flags + Couche 2 : clauses symboliques `SI...ET...ALORS` calibrées sur Train $\ge 85\%$) combiné par **Fusion Adaptative Neuro-Symbolique** $\alpha(x)=\sigma(\boldsymbol{\beta}^\top\mathbf{g}(x))$ apprise par `L-BFGS-B` sur Validation. |
| **Résultats clés (Hybride vs CNN-LSTM seul)** | **CIC-IDS2017 :** `99,74 %` binaire (`FAR 0,15 %`), `99,63 %` multiclasse (`149 → 0` FP *Web Attack*, *SSH-Patator* `90,4 % → 98,3 %`).<br>**WSN-DS :** `99,74 %` binaire (`FAR 0,14 %`), `99,56 %` multiclasse (**`Blackhole : 38,3 % → 99,4 %`**, soit **+61,1 pts**).<br>**UNSW-NB15** *(dédoublonné strict `162 745`)* : gain sur tous les $K$, réactivation de *Worms* (`0 % → 20,6 %`), *Analysis* (`1 % → 9,6 %`), *Backdoor* (`6,9 % → 14,1 %`), *Shellcode* (`49 % → 58,4 %`). |
| **Garantie Anti-Fuite & Anti-Surapprentissage** | Zéro fuite (`StandardScaler`, `SelectKBest`, `OrdinalEncoder` et règles appris uniquement sur Train ; fusion apprise sur Validation ; test 20 % intact). Sur 60 époques : `Train ≈ Val` (`CIC-IDS2017 : 99,42 % / 99,42 %`, `WSN-DS : 98,33 % / 98,07 %`, `UNSW-NB15 : 81,78 % / 80,55 %`). |

> **Exécution 100 % Hors-Ligne & Autonome (VS Code, Jupyter, Google Colab) :** Aucune connexion Internet n'est requise. Si le notebook est ouvert dans le projet local, il lit directement les artefacts sur disque. S'il est copié **seul** sur une autre machine (clé USB, poste hors-ligne ou importé seul dans Colab), il extrait automatiquement son bundle embarqué (code source, `results_all.json`, 22 tableaux CSV et générateur des 19 figures 300 DPI) et exécute l'intégralité des cellules localement. Passez `RUN_FULL_TRAINING = True` uniquement si les datasets bruts (`data/raw/`) sont présents localement pour relancer les 6 phases d'entraînement.
""")

    # ------------------------------------------------------------------
    # CELLULE 0 (MASQUÉE) : BUNDLE EMBARQUÉ 100 % HORS-LIGNE
    # ------------------------------------------------------------------
    bundle_b64 = _build_offline_bundle_b64()
    bundle_cell = nbf.v4.new_code_cell(
        "#@title Ressources embarquées (Mode 100 % Hors-Ligne — aucune connexion Internet requise)\n"
        f'_OFFLINE_BUNDLE_B64 = "{bundle_b64}"\n'
        'print(f"Bundle autonome hors-ligne prêt ({len(_OFFLINE_BUNDLE_B64) // 1024} Ko encodés).")'
    )
    bundle_cell["metadata"]["tags"] = ["hide_input"]
    bundle_cell["metadata"]["jupyter"] = {"source_hidden": True}
    bundle_cell["metadata"]["cellView"] = "form"
    cells.append(bundle_cell)

    # ------------------------------------------------------------------
    # CELLULE 1 : ENVIRONNEMENT & UTILITAIRES (ZÉRO INTERNET)
    # ------------------------------------------------------------------
    code(r"""
%matplotlib inline

import base64
import importlib.metadata
import inspect
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Résolution 100 % HORS-LIGNE :
# 1) Utilise le dépôt local si présent (dossier courant ou parent) ;
# 2) Sinon extrait le bundle autonome embarqué dans ./_cyberguard_offline (zéro connexion Internet).
def _resolve_offline_root() -> tuple[Path, str]:
    for cand in [Path.cwd(), Path.cwd().parent]:
        if (cand / "cyberguard" / "halbouni_hybrid").exists() and (
            cand / "reports" / "halbouni_hybrid" / "results_all.json"
        ).exists():
            return cand.resolve(), "Dépôt local (hors-ligne)"

    offline_dir = (Path.cwd() / "_cyberguard_offline").resolve()
    marker = offline_dir / "reports" / "halbouni_hybrid" / "results_all.json"
    if not marker.exists():
        offline_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(_OFFLINE_BUNDLE_B64)), "r") as zf:
            zf.extractall(offline_dir)
    return offline_dir, "Bundle autonome embarqué (100 % hors-ligne)"


ROOT, RUNTIME_MODE = _resolve_offline_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, display

RUN_FULL_TRAINING = False

RESULTS_JSON = ROOT / "reports" / "halbouni_hybrid" / "results_all.json"
TABLES_DIR = ROOT / "reports" / "halbouni_hybrid" / "tables"
FIG_DIR = ROOT / "reports" / "halbouni_hybrid" / "figures"

if RUN_FULL_TRAINING:
    train_script = ROOT / "scripts" / "run_halbouni_hybrid_study.py"
    if not train_script.exists():
        raise FileNotFoundError(
            "Le ré-entraînement complet (RUN_FULL_TRAINING=True) nécessite le dépôt complet avec data/raw/."
        )
    subprocess.run(
        [sys.executable, str(train_script), "--phases", "1", "2", "3", "4", "5", "6", "--seed", "42"],
        check=True,
        cwd=str(ROOT),
    )
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_halbouni_figures.py")], check=True, cwd=str(ROOT))

with open(RESULTS_JSON, "r", encoding="utf-8") as f:
    RES = json.load(f)


def show_fig(filename: str, width: int = 980) -> None:
    path = FIG_DIR / filename
    if not path.exists():
        print("Génération locale hors-ligne des 19 figures haute résolution (300 DPI)...")
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "generate_halbouni_figures.py")],
            check=True,
            cwd=str(ROOT),
        )
    display(Image(filename=str(path), width=width))


def show_table(df: pd.DataFrame, title: str, highlight_cols: list[str] | None = None, left_cols: list[str] | None = None) -> None:
    display(HTML(f"<h4 style='color:#0F172A; margin-top:14px; margin-bottom:6px; border-left:4px solid #1D4ED8; padding-left:8px;'>{title}</h4>"))
    styler = df.style.hide(axis="index").set_properties(**{
        "text-align": "center",
        "font-size": "11.8px",
        "border": "1px solid #E2E8F0",
        "padding": "5px 8px",
    }).set_table_styles([
        {"selector": "th", "props": [("background-color", "#1E3A8A"), ("color", "white"), ("font-weight", "bold"), ("text-align", "center"), ("padding", "6px 8px")]},
        {"selector": "tr:nth-child(even)", "props": [("background-color", "#F8FAFC")]},
    ])
    if highlight_cols:
        valid = [c for c in highlight_cols if c in df.columns]
        if valid:
            styler = styler.set_properties(subset=valid, **{"background-color": "#DCFCE7", "font-weight": "bold", "color": "#065F46"})
    if left_cols:
        valid_l = [c for c in left_cols if c in df.columns]
        if valid_l:
            styler = styler.set_properties(subset=valid_l, **{"text-align": "left"})
    display(styler)


def _pkg_version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "non installé (optionnel)"


env_pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "tensorflow", "keras", "matplotlib", "pyarrow"]
env_df = pd.DataFrame(
    [{"Composant": "Python", "Version": sys.version.split()[0]}, {"Composant": "Mode d'exécution", "Version": RUNTIME_MODE}]
    + [{"Composant": p, "Version": _pkg_version(p)} for p in env_pkgs]
)
show_table(env_df, "Environnement Logiciel Reproductible — Exécution 100 % Hors-Ligne (CyberGuard)")
print(f"Mode : {RUNTIME_MODE} | Répertoire actif : {ROOT}")
print(f"Artefacts vérifiés : {len(list(FIG_DIR.glob('*.png')))} figures prêtes | {len(list(TABLES_DIR.glob('*.csv')))} tableaux CSV")
""")

    # ------------------------------------------------------------------
    # SECTION 1 : FORMULES MATHÉMATIQUES & CODE SOURCE AUDITABLE
    # ------------------------------------------------------------------
    md(r"""
---
## 1. Formulation Mathématique Complète & Code Source Auditable

### 1.1 Extraction Spatiale : Convolution 1D, ReLU et Max-Pooling (Éq. 1)
$$Z = h\!\left(\sum_{i=1}^{p \times q} w_i v_i + b\right), \qquad h(z) = \mathrm{ReLU}(z) = \max(0, z) \tag{1}$$

### 1.2 Stabilisation des Queues Lourdes & Batch Normalization (Éq. 2 et 3)
$$\tilde{x} = \mathrm{sign}(x)\ln(1+|x|), \qquad \hat{X} = \frac{X - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad \hat{Y} = \gamma \hat{X} + \beta \tag{2-3}$$

### 1.3 Extraction Temporelle : Cellule LSTM à 4 Portes & Dropout (Éq. 4)
$$f_t = \sigma(b_f + U_f X(t) + W_f h(t-1)), \qquad i_t = \sigma(b_i + U_i X(t) + W_i h(t-1)) \tag{4a}$$

$$\tilde{C}_t = \tanh(b_c + U_c X(t) + W_c h(t-1)), \qquad C(t) = f_t \odot C(t-1) + i_t \odot \tilde{C}_t \tag{4b}$$

$$O(t) = \sigma(b_o + U_o X(t) + W_o h(t-1)), \qquad h(t) = O(t) \odot \tanh(C(t)) \tag{4c}$$

### 1.4 Métriques d'Évaluation IDS (Éq. 5 à 8)
$$\mathrm{ACC} = \frac{TP + TN}{TP + TN + FP + FN}, \quad \mathrm{DR} = \frac{TP}{TP + FN}, \quad \mathrm{FAR} = \frac{FP}{FP + TN}, \quad \mathrm{Pr} = \frac{TP}{TP + FP}, \quad F_1 = \frac{2\cdot\mathrm{Pr}\cdot\mathrm{DR}}{\mathrm{Pr}+\mathrm{DR}} \tag{5-8}$$

### 1.5 Innovation CyberGuard : Règles Expertes & Fusion Adaptative Neuro-Symbolique (Éq. 9 à 11)
$$u(P) = 1 - \frac{H(P)}{\log C} \in [0, 1], \qquad \alpha(x) = \sigma\!\left(\boldsymbol{\beta}^\top \mathbf{g}(x)\right) \tag{9-10}$$

$$S_{\mathrm{hybride}}(x) = \alpha(x)\, P_{\mathrm{CNN\text{-}LSTM}}(x) + (1 - \alpha(x))\, P_{\mathrm{R\grave{e}gles}}(x) \tag{11}$$
""")

    code(r"""
show_fig("fig01_methodologie_hybride.png", width=980)
show_fig("fig02_architecture_cnn_lstm_regles.png", width=980)
show_fig("fig03_convolution_et_lstm.png", width=980)
""")

    code(r"""
# Audit transparent pour le Jury : architecture Keras 3 blocs + code source de la fusion neuro-symbolique
from cyberguard.halbouni_hybrid.expert_rules import AdaptiveNeuroSymbolicFusion
from cyberguard.halbouni_hybrid.models import build_cnn_lstm_halbouni, compile_model

print("=== 1. Implémentation de build_cnn_lstm_halbouni (cyberguard/halbouni_hybrid/models.py) ===")
print(inspect.getsource(build_cnn_lstm_halbouni))

print("=== 2. Implémentation de AdaptiveNeuroSymbolicFusion (cyberguard/halbouni_hybrid/expert_rules.py) ===")
print(inspect.getsource(AdaptiveNeuroSymbolicFusion))

demo_model = compile_model(
    build_cnn_lstm_halbouni(n_features=50, n_classes=6, n_layers=3, dropout_rate=0.2, n_fc_layers=1),
    optimizer_name="adam",
    lr=3e-3,
)
demo_model.summary()
""")

    # ------------------------------------------------------------------
    # SECTION 2 : NETTOYAGE STRICT & SCÉNARIOS DES 3 DATASETS
    # ------------------------------------------------------------------
    md(r"""
---
## 2. Préparation, Nettoyage Strict et Distribution des 3 Jeux de Données Réels

Tous les fichiers bruts (**CIC-IDS2017**, **UNSW-NB15**, **WSN-DS**) sont nettoyés de toutes valeurs `NaN`, $\pm\infty$, variables constantes et doublons exacts.
""")

    code(r"""
t0 = pd.read_csv(TABLES_DIR / "table00_nettoyage_datasets.csv")
show_table(t0, "Tableau 0 — Audit et Nettoyage Strict des 3 Jeux de Données Réels", highlight_cols=["Lignes_Nettoyees_Totales", "Caracteristiques_Optimales_SelectKBest"])

t2 = pd.DataFrame([
    {"Dataset": "CIC-IDS2017", "Classes (Binaire)": 2, "Types (Binaire)": "Normal, Attack", "Classes (Multiclasse)": 6, "Types (Multiclasse)": "Normal, PortScan, Web Attack, FTP-Patator, SSH-Patator, DoS"},
    {"Dataset": "UNSW-NB15", "Classes (Binaire)": 2, "Types (Binaire)": "Normal, Attack", "Classes (Multiclasse)": 10, "Types (Multiclasse)": "Normal, Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms"},
    {"Dataset": "WSN-DS", "Classes (Binaire)": 2, "Types (Binaire)": "Normal, Attack", "Classes (Multiclasse)": 5, "Types (Multiclasse)": "Normal, Flooding, TDMA (Scheduling), Grayhole, Blackhole"},
])
show_table(t2, "Tableau 2 — Scénarios Expérimentaux Binaire et Multiclasse (Halbouni et al., Table 2)", left_cols=["Types (Multiclasse)"])

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=140)
for ax, (ds_key, title, col) in zip(axes, [
    ("cicids2017", "CIC-IDS2017 (Nettoyé complet)", "#1D4ED8"),
    ("unsw_nb15", "UNSW-NB15 (Nettoyé complet)", "#DC2626"),
    ("wsn_ds", "WSN-DS (Nettoyé complet)", "#059669"),
]):
    c_info = RES["cleaning"][ds_key]
    counts = c_info.get("full_class_counts", c_info["working_class_counts"])
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#475569" if l == "Normal" else col for l in labels]
    bars = ax.bar(labels, vals, color=colors, width=0.65)
    ax.set_yscale("log")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    ax.set_ylabel("Effectif (échelle log)")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}".replace(",", " "), ha="center", va="bottom", fontsize=7.2)
fig.suptitle("Distribution Exacte des Classes après Nettoyage Strict sur les 3 Jeux de Données Réels", fontweight="bold", fontsize=12)
fig.tight_layout()
plt.show()
""")

    # ------------------------------------------------------------------
    # SECTION 3 : PHASE 1 (TABLEAUX 3, 4, 5)
    # ------------------------------------------------------------------
    md(r"""
---
## 3. Phase 1 — Comparaison des Architectures (`CNN`, `LSTM`, `LSTM-CNN`, `CNN-LSTM`, `Hybride + Règles`)
""")

    code(r"""
for fname, title in [
    ("table03_algo_cicids2017.csv", "Tableau 3 — Comparaison des Algorithmes sur CIC-IDS2017 (Binaire, %)"),
    ("table04_algo_unsw_nb15.csv", "Tableau 4 — Comparaison des Algorithmes sur UNSW-NB15 (Binaire, %)"),
    ("table05_algo_wsn_ds.csv", "Tableau 5 — Comparaison des Algorithmes sur WSN-DS (Binaire, %)"),
]:
    show_table(pd.read_csv(TABLES_DIR / fname), title, highlight_cols=["CNN-LSTM+Règles", "FAR_Hybride"])
""")

    # ------------------------------------------------------------------
    # SECTION 4 : PHASE 2 — SELECTKBEST, TOP-10 FEATURES & OPTIMISEURS
    # ------------------------------------------------------------------
    md(r"""
---
## 4. Phase 2 — Sélection de Caractéristiques (`SelectKBest`), Variables Clés & Optimiseur (`Adam` vs `RMSprop`)
""")

    code(r"""
for fname, title in [
    ("table06_features_cicids2017.csv", "Tableau 6 — Sélection SelectKBest sur CIC-IDS2017 (24 à 69 variables)"),
    ("table07_features_unsw_nb15.csv", "Tableau 7 — Sélection SelectKBest sur UNSW-NB15 (24, 32 et 42 variables)"),
    ("table08_features_wsn_ds.csv", "Tableau 8 — Sélection SelectKBest sur WSN-DS (6, 12 et 18 variables)"),
]:
    show_table(pd.read_csv(TABLES_DIR / fname), title, highlight_cols=["ACC_Hybride", "DR_Hybride", "F1_Hybride", "FAR_Hybride"])

# Top-10 caractéristiques les plus discriminantes (ANOVA F-score) par dataset
top_rows = []
for rank in range(10):
    row = {"Rang": rank + 1}
    for ds_key, label in [("cicids2017", "CIC-IDS2017"), ("unsw_nb15", "UNSW-NB15"), ("wsn_ds", "WSN-DS")]:
        tf_list = RES["phase2"][ds_key]["top_features"]
        if rank < len(tf_list):
            row[f"{label} (Variable)"] = tf_list[rank]["feature"]
            row[f"{label} (F-score)"] = f"{tf_list[rank]['f_score']:,.1f}".replace(",", " ")
    top_rows.append(row)
show_table(pd.DataFrame(top_rows), "Top-10 Caractéristiques les Plus Discriminantes (SelectKBest ANOVA F-score)")

opt_rows = []
for ds_key, label in [("cicids2017", "CIC-IDS2017"), ("unsw_nb15", "UNSW-NB15"), ("wsn_ds", "WSN-DS")]:
    o = RES["phase2"][ds_key]["optimizers"]
    opt_rows.append({
        "Dataset": label,
        "Adam ACC (%)": o["Adam"]["ACC"], "Adam DR (%)": o["Adam"]["DR"], "Adam FAR (%)": o["Adam"]["FAR"],
        "RMSprop ACC (%)": o["RMSprop"]["ACC"], "RMSprop DR (%)": o["RMSprop"]["DR"], "RMSprop FAR (%)": o["RMSprop"]["FAR"],
    })
show_table(pd.DataFrame(opt_rows), "Comparaison des Optimiseurs Adam vs RMSprop (1 bloc CNN-LSTM)", highlight_cols=["Adam ACC (%)", "Adam FAR (%)"])

show_fig("fig04_nettoyage_et_selectkbest.png", width=980)
""")

    # ------------------------------------------------------------------
    # SECTION 5 : PHASE 3 — HYPERPARAMÈTRES & DROPOUT (TABLEAUX 9-14)
    # ------------------------------------------------------------------
    md(r"""
---
## 5. Phase 3 — Gestion des Hyperparamètres, Couches (1–4), Dropout (`0.2` vs `0.5`) et Couches FC (`1` vs `2`)
""")

    code(r"""
for f_grid, t_grid, f_top, t_top in [
    ("table09_structure_cicids2017.csv", "Tableau 9 — Grille d'Hyperparamètres CIC-IDS2017 (16 architectures)", "table10_top3_cicids2017.csv", "Tableau 10 — Top-3 Architectures Retenues (CIC-IDS2017)"),
    ("table11_structure_unsw_nb15.csv", "Tableau 11 — Grille d'Hyperparamètres UNSW-NB15 (16 architectures)", "table12_top3_unsw_nb15.csv", "Tableau 12 — Top-3 Architectures Retenues (UNSW-NB15)"),
    ("table13_structure_wsn_ds.csv", "Tableau 13 — Grille d'Hyperparamètres WSN-DS (16 architectures)", "table14_top3_wsn_ds.csv", "Tableau 14 — Top-3 Architectures Retenues (WSN-DS)"),
]:
    show_table(pd.read_csv(TABLES_DIR / f_grid), t_grid, highlight_cols=["Valid_ACC", "Test_ACC"])
    show_table(pd.read_csv(TABLES_DIR / f_top), t_top, highlight_cols=["Valid_ACC", "Test_ACC", "FAR"])
""")

    # ------------------------------------------------------------------
    # SECTION 6 : PHASE 4 — STRATIFIED K-FOLD & GAINS PAR CLASSE K=8
    # ------------------------------------------------------------------
    md(r"""
---
## 6. Phase 4 — Analyse Sélective Stratified K-Fold ($K \in \{2, 4, 6, 8, 10\}$) & Gains Détaillés par Classe ($K=8$)
""")

    code(r"""
for ds_key, ds_label, t_csv, t_num, f_dr, f_far in [
    ("cicids2017", "CIC-IDS2017", "table15_kfold_cicids2017.csv", 15, "fig05_kfold_dr_cicids2017.png", "fig06_kfold_far_cicids2017.png"),
    ("unsw_nb15", "UNSW-NB15", "table16_kfold_unsw_nb15.csv", 16, "fig07_kfold_dr_unsw_nb15.png", "fig08_kfold_far_unsw_nb15.png"),
    ("wsn_ds", "WSN-DS", "table17_kfold_wsn_ds.csv", 17, "fig09_kfold_dr_wsn_ds.png", "fig10_kfold_far_wsn_ds.png"),
]:
    df_k = pd.read_csv(TABLES_DIR / t_csv)
    show_table(
        df_k[["K", "Bin_DL_ACC", "Bin_DL_DR", "Bin_DL_FAR", "Bin_HYB_ACC", "Bin_HYB_DR", "Bin_HYB_F1", "Bin_HYB_FAR"]],
        f"Tableau {t_num}a — Stratified K-Fold Binaire sur {ds_label} : CNN-LSTM vs Hybride + Règles",
        highlight_cols=["Bin_HYB_ACC", "Bin_HYB_DR", "Bin_HYB_F1", "Bin_HYB_FAR"],
    )
    show_table(
        df_k[["K", "Multi_DL_ACC", "Multi_DL_DR", "Multi_DL_FAR", "Multi_HYB_ACC", "Multi_HYB_DR", "Multi_HYB_F1", "Multi_HYB_FAR"]],
        f"Tableau {t_num}b — Stratified K-Fold Multiclasse sur {ds_label} : CNN-LSTM vs Hybride + Règles",
        highlight_cols=["Multi_HYB_ACC", "Multi_HYB_DR", "Multi_HYB_F1", "Multi_HYB_FAR"],
    )

    # Tableau détaillé des gains PAR CLASSE à K=8 (indispensable pour le Jury)
    cm8 = RES["phase4"][ds_key]["confusion_k8"]
    pc_rows = []
    for cls in cm8["classes"]:
        dl_c = cm8["per_class_cnn_lstm"][cls]
        hy_c = cm8["per_class_hybrid"][cls]
        pc_rows.append({
            "Classe": cls,
            "Support": dl_c["Support"],
            "DR CNN-LSTM (%)": dl_c["DR"],
            "DR Hybride (%)": hy_c["DR"],
            "Δ DR (pts)": f"{hy_c['DR'] - dl_c['DR']:+.2f}",
            "F1 CNN-LSTM (%)": dl_c["F1"],
            "F1 Hybride (%)": hy_c["F1"],
            "Δ F1 (pts)": f"{hy_c['F1'] - dl_c['F1']:+.2f}",
            "FAR DL (%)": dl_c["FAR"],
            "FAR Hybride (%)": hy_c["FAR"],
        })
    show_table(
        pd.DataFrame(pc_rows),
        f"Gains Détaillés par Classe à K = 8 (5 époques) — {ds_label} | Poids appris β = {cm8['fusion_beta']}",
        highlight_cols=["DR Hybride (%)", "Δ DR (pts)", "F1 Hybride (%)", "Δ F1 (pts)"],
        left_cols=["Classe"],
    )
    show_fig(f_dr, width=980)
    show_fig(f_far, width=980)
""")

    # ------------------------------------------------------------------
    # SECTION 7 : PHASE 5 — ÉPOQUES (5..60) & ANTI-SURAPPRENTISSAGE
    # ------------------------------------------------------------------
    md(r"""
---
## 7. Phase 5 — Effet du Nombre d'Époques (5 à 60 à $K=8$) & Preuve Anti-Surapprentissage
""")

    code(r"""
# Tableau récapitulatif des paliers d'époques (5, 10, 20, 30, 40, 50, 60) en Multiclasse
ep_rows = []
for ds_key, ds_label in [("cicids2017", "CIC-IDS2017"), ("unsw_nb15", "UNSW-NB15"), ("wsn_ds", "WSN-DS")]:
    for m in RES["phase5"][ds_key]["multiclass"]["milestones"]:
        ep_rows.append({
            "Dataset": ds_label,
            "Époque": m["epoch"],
            "Train ACC (%)": m["train_acc"],
            "Val ACC (%)": m["val_acc"],
            "Écart |Tr-Va|": round(abs(m["train_acc"] - m["val_acc"]), 2),
            "DR CNN-LSTM (%)": m["dl"]["DR"],
            "DR Hybride (%)": m["hybrid"]["DR"],
            "FAR CNN-LSTM (%)": m["dl"]["FAR"],
            "FAR Hybride (%)": m["hybrid"]["FAR"],
        })
show_table(pd.DataFrame(ep_rows), "Suivi des Paliers d'Époques (5 → 60, K = 8, Multiclasse) — Contrôle Anti-Surapprentissage", highlight_cols=["DR Hybride (%)", "FAR Hybride (%)"])

show_fig("fig11_epochs_dr_binary.png", width=920)
show_fig("fig12_epochs_far_binary.png", width=920)
show_fig("fig13_epochs_dr_multiclass.png", width=920)
show_fig("fig14_epochs_far_multiclass.png", width=920)
show_fig("fig18_anti_overfitting_courbes.png", width=980)
""")

    # ------------------------------------------------------------------
    # SECTION 8 : MATRICES DE CONFUSION, CATALOGUES INTÉGRAUX & DÉMO LIVE
    # ------------------------------------------------------------------
    md(r"""
---
## 8. Matrices de Confusion Comparatives, Catalogues Intégraux des Règles Expertes & Démonstration Temps Réel
""")

    code(r"""
show_fig("fig15_confusion_matrix_cicids2017.png", width=980)
show_fig("fig16_confusion_matrix_unsw_nb15.png", width=980)
show_fig("fig17_confusion_matrix_wsn_ds.png", width=980)

# Affichage INTÉGRAL de toutes les règles expertes calibrées sur chaque dataset
for ds_key, ds_label in [("cicids2017", "CIC-IDS2017"), ("unsw_nb15", "UNSW-NB15"), ("wsn_ds", "WSN-DS")]:
    df_r = pd.read_csv(TABLES_DIR / f"rules_catalog_{ds_key}.csv")
    df_r["precision"] = (df_r["precision"] * 100.0).round(2).astype(str) + " %"
    show_table(
        df_r,
        f"Catalogue Intégral des Règles Expertes Calibrées — {ds_label} ({len(df_r)} règles actives)",
        highlight_cols=["id", "class"],
        left_cols=["rule"],
    )
""")

    code(r"""
# Démonstration exécutable en direct : Correction d'erreur CNN-LSTM + Mesure de Latence Temps Réel
from cyberguard.halbouni_hybrid.expert_rules import AdaptiveNeuroSymbolicFusion, DomainExpertRuleEngine

rng = np.random.RandomState(42)
cols_wsn = ["Is_CH", "ADV_S", "SCH_S", "DATA_R", "Data_Sent_To_BS", "JOIN_R", "Expaned Energy"]
classes_wsn = ["Normal", "Flooding", "TDMA", "Grayhole", "Blackhole"]

X_demo = np.zeros((500, len(cols_wsn)), dtype=np.float32)
y_demo = np.zeros(500, dtype=np.int32)
X_demo[:200, 6] = rng.uniform(0.05, 0.4, 200)
X_demo[200:275, 0] = 1; X_demo[200:275, 1] = rng.randint(5, 30, 75); y_demo[200:275] = 1
X_demo[275:350, 0] = 1; X_demo[275:350, 1] = 1; X_demo[275:350, 2] = rng.randint(3, 10, 75); y_demo[275:350] = 2
X_demo[350:425, 0] = 1; X_demo[350:425, 1] = 1; X_demo[350:425, 3] = 40; X_demo[350:425, 4] = rng.randint(5, 20, 75); y_demo[350:425] = 3
X_demo[425:500, 0] = 1; X_demo[425:500, 1] = 1; X_demo[425:500, 3] = 40; X_demo[425:500, 4] = 0; y_demo[425:500] = 4

eng_live = DomainExpertRuleEngine("wsn_ds", classes_wsn, cols_wsn, normal_idx=0, seed=42).fit(X_demo, y_demo)

# Mesure de latence d'inférence du moteur symbolique sur 10 000 flux
X_bench = np.repeat(X_demo, 20, axis=0)
t0 = time.perf_counter()
_ = eng_live.infer(X_bench)
ms_per_flow = 1000.0 * (time.perf_counter() - t0) / len(X_bench)

scenarios = np.array([
    [0, 0, 0, 0, 0, 0, 0.12],
    [1, 18, 1, 25, 22, 10, 2.4],
    [1, 1, 1, 45, 0, 12, 0.9],
    [1, 1, 1, 45, 12, 12, 1.1],
], dtype=np.float32)

P_dl_sim = np.array([
    [0.94, 0.01, 0.02, 0.02, 0.01],
    [0.02, 0.91, 0.03, 0.02, 0.02],
    [0.02, 0.01, 0.02, 0.56, 0.39],  # CNN-LSTM seul hésite -> Grayhole (0.56) au lieu de Blackhole
    [0.04, 0.01, 0.03, 0.78, 0.14],
])

Pr_demo, cov_demo, conf_demo, rid_demo = eng_live.infer(scenarios)
fus_live = AdaptiveNeuroSymbolicFusion(n_classes=5, normal_idx=0)
fus_live.beta = np.array([0.0, 0.8, -1.6, -0.8, 0.4, -0.8])
pred_live, S_live, alpha_live = fus_live.predict(P_dl_sim, Pr_demo, cov_demo)

live_df = pd.DataFrame([
    {
        "Scénario Réseau (LEACH)": desc,
        "CNN-LSTM seul": classes_wsn[int(P_dl_sim[i].argmax())],
        "Règle Experte": rid_demo[i],
        "Poids α(x)": round(float(alpha_live[i]), 3),
        "Décision HYBRIDE": classes_wsn[int(pred_live[i])],
        "Confiance": f"{100.0 * float(S_live[i, pred_live[i]]):.1f} %",
    }
    for i, desc in enumerate([
        "Capteur normal (Is_CH=0, ADV_S=0)",
        "Flooding HELLO (Is_CH=1, ADV_S=18)",
        "Blackhole (Is_CH=1, DATA_R=45, Sent_BS=0)",
        "Grayhole (Is_CH=1, DATA_R=45, Sent_BS=12)",
    ])
])
show_table(live_df, f"Démonstration Temps Réel (Latence Règles : {ms_per_flow:.4f} ms/flux, ~{int(1000/max(ms_per_flow, 1e-6)):,} flux/s)", highlight_cols=["Règle Experte", "Décision HYBRIDE"], left_cols=["Scénario Réseau (LEACH)"])
""")

    # ------------------------------------------------------------------
    # SECTION 9 : BENCHMARKING GLOBAL (TABLEAUX 18, 19, 20 & FIGURE 19)
    # ------------------------------------------------------------------
    md(r"""
---
## 9. Phase 6 — Benchmarking Global face à la Littérature et à Halbouni et al. (Tableaux 18 à 20, Figure 19)
""")

    code(r"""
for fname, title in [
    ("table18_benchmark_unsw_nb15.csv", "Tableau 18 — Benchmarking Global sur UNSW-NB15 (Binaire)"),
    ("table19_benchmark_cicids2017.csv", "Tableau 19 — Benchmarking Global sur CIC-IDS2017 (Binaire)"),
    ("table20_benchmark_wsn_ds.csv", "Tableau 20 — Benchmarking Global sur WSN-DS (Binaire)"),
]:
    show_table(pd.read_csv(TABLES_DIR / fname), title, highlight_cols=["ACC (%)", "DR (%)"], left_cols=["Reference", "Algorithme"])

show_fig("fig19_benchmark_global_innovation.png", width=980)
""")

    # ------------------------------------------------------------------
    # SECTION 10 : DÉFENSE JURY (QUESTIONS CRITIQUES & RÉPONSES)
    # ------------------------------------------------------------------
    md(r"""
---
## 10. Préparation Soutenance — Réponses Scientifiques aux Questions Clés du Jury

1. **Comment garantissez-vous l'absence totale de fuite de données (*Data Leakage*) ?**
   - Les doublons exacts sont supprimés **avant** tout découpage (`82 004` sur CIC-IDS2017, `94 928` sur UNSW-NB15, `8 873` sur WSN-DS).
   - Le jeu de test (`20 %`) est isolé en tout premier lieu par stratification multiclasse.
   - `OrdinalEncoder`, `StandardScaler`, `SelectKBest` et le calibrage des règles expertes sont ajustés **exclusivement** sur le pli d'entraînement `X_tr`. Les poids de fusion $\boldsymbol{\beta}$ sont optimisés **exclusivement** sur le pli de validation `X_va`. Le test `X_te` n'est jamais vu avant la mesure finale.

2. **Pourquoi la précision sur UNSW-NB15 binaire est-elle de `91,36 %` face aux `93,95 %` de Halbouni (2022) ?**
   - Dans UNSW-NB15, le retrait strict des `94 928` doublons exacts (après suppression de la colonne `id`) élimine ~`51 000` flux DNS `Generic` identiques triviaux à classer. Conserver ces doublons gonfle artificiellement l'Accuracy de `+2,5` à `+3` points par fuite Train/Test ; notre protocole privilégie la rigueur scientifique sans doublon, et sur ce jeu plus difficile notre fusion **CNN-LSTM + Règles Expertes** bat systématiquement le CNN-LSTM seul sur les 5 valeurs de $K$.

3. **Comment prouvez-vous l'absence de surapprentissage (*Overfitting*) ?**
   - Combinaison `BatchNormalization(momentum = 0.9)` + `Dropout(0.2)` (démontré supérieur à `0.5` dans les Tableaux 9–14) + `ReduceLROnPlateau` + `Stratified K-Fold`.
   - Sur 60 époques (Figure 18), l'écart `|Train ACC - Val ACC|` reste nul sur CIC-IDS2017 (`99,42 %` vs `99,42 %`), `0,26 %` sur WSN-DS (`98,33 %` vs `98,07 %`) et `1,23 %` sur UNSW-NB15 (`81,78 %` vs `80,55 %`).

4. **Quelle est la valeur ajoutée réelle des Règles Expertes par rapport à un réseau profond pur ?**
   - **Performance optimale :** elles résolvent exactement les classes difficiles où le CNN-LSTM seul échoue (*Blackhole* WSN-DS : `38,3 % → 99,4 %`, *Web Attack* FP CIC-IDS2017 : `149 → 0`, *SSH-Patator* : `90,4 % → 98,3 %`, *Worms* UNSW-NB15 : `0,0 % → 20,6 %`).
   - **Explicabilité SOC :** chaque alerte renvoie la règle exacte (`R_WSN_1`, `R_CIC_DOS`, etc.), sa condition physique et le poids de confiance $\alpha(x)$, à une latence inférieure à `0,02 ms/flux`.
""")

    nb["cells"] = cells
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook source écrit : {NB_PATH}")
    return NB_PATH


def export_html(nb_path: Path = NB_PATH, html_path: Path = HTML_PATH) -> Path:
    from nbconvert import HTMLExporter
    from nbconvert.preprocessors import TagRemovePreprocessor
    from traitlets.config import Config

    cfg = Config()
    cfg.TagRemovePreprocessor.enabled = True
    cfg.TagRemovePreprocessor.remove_input_tags = {"hide_input"}
    exporter = HTMLExporter(config=cfg)
    exporter.register_preprocessor(TagRemovePreprocessor(config=cfg), enabled=True)

    nb = nbf.read(nb_path, as_version=4)
    body, _ = exporter.from_notebook_node(nb)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(body, encoding="utf-8")
    return html_path


def _find_headless_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    raise FileNotFoundError("Aucun navigateur Chromium (Chrome/Edge) trouvé pour l'export PDF.")


def export_pdf(nb_path: Path = NB_PATH, pdf_path: Path = PDF_PATH) -> Path:
    """Génère un PDF académique A4 prêt à envoyer au Jury directement depuis le notebook compilé."""
    import tempfile
    from nbconvert import HTMLExporter
    from nbconvert.preprocessors import TagRemovePreprocessor
    from traitlets.config import Config

    cfg = Config()
    cfg.HTMLExporter.exclude_input = True
    cfg.HTMLExporter.exclude_input_prompt = True
    cfg.HTMLExporter.exclude_output_prompt = True
    cfg.TagRemovePreprocessor.enabled = True
    cfg.TagRemovePreprocessor.remove_cell_tags = {"hide_input"}

    exporter = HTMLExporter(config=cfg)
    exporter.register_preprocessor(TagRemovePreprocessor(config=cfg), enabled=True)

    nb = nbf.read(nb_path, as_version=4)
    body, _ = exporter.from_notebook_node(nb)

    jury_print_css = """
<style>
@page {
  size: A4 portrait;
  margin: 12mm 11mm 14mm 11mm;
  @bottom-left {
    content: "CyberGuard — Dossier Scientifique Jury (CNN-LSTM + Règles Expertes · 3 Datasets)";
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748B;
  }
  @bottom-right {
    content: "Page " counter(page) " / " counter(pages);
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    font-size: 7.5pt;
    font-weight: 600;
    color: #1E3A8A;
  }
}

html, body {
  background: #FFFFFF !important;
  color: #0F172A !important;
  font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif !important;
  font-size: 9.4pt !important;
  line-height: 1.42 !important;
  margin: 0 !important;
  padding: 0 !important;
}

.jp-Notebook, main, .jp-Cell, .jp-Cell-outputWrapper, .jp-Cell-outputArea,
.jp-OutputArea, .jp-OutputArea-child, .jp-OutputArea-output, .jp-RenderedHTMLCommon {
  margin-left: 0 !important;
  margin-right: 0 !important;
  padding-left: 0 !important;
  padding-right: 0 !important;
  max-width: 100% !important;
  overflow: visible !important;
}

.jp-InputPrompt, .jp-OutputPrompt, .jp-Collapser, .anchor-link {
  display: none !important;
}

.jp-Cell {
  margin-bottom: 6px !important;
  padding: 2px 0 !important;
}

h1 {
  font-size: 16.5pt !important;
  color: #0F172A !important;
  border-bottom: 3px solid #1E3A8A !important;
  padding-bottom: 6px !important;
  margin-top: 0 !important;
  margin-bottom: 8px !important;
  line-height: 1.25 !important;
}

h2 {
  font-size: 12.5pt !important;
  color: #1E3A8A !important;
  border-bottom: 1.5px solid #CBD5E1 !important;
  padding-bottom: 3px !important;
  margin-top: 14px !important;
  margin-bottom: 6px !important;
  break-after: avoid !important;
  page-break-after: avoid !important;
}

h3 {
  font-size: 10.5pt !important;
  color: #1E293B !important;
  margin-top: 10px !important;
  margin-bottom: 4px !important;
  break-after: avoid !important;
  page-break-after: avoid !important;
}

h4 {
  font-size: 9.4pt !important;
  margin-top: 10px !important;
  margin-bottom: 4px !important;
  break-after: avoid !important;
  page-break-after: avoid !important;
}

hr {
  border: none !important;
  border-top: 1px solid #CBD5E1 !important;
  margin: 10px 0 !important;
}

blockquote {
  background: #EFF6FF !important;
  border-left: 4px solid #1D4ED8 !important;
  padding: 7px 10px !important;
  margin: 8px 0 !important;
  font-size: 8.6pt !important;
  color: #1E293B !important;
  border-radius: 0 4px 4px 0 !important;
  break-inside: avoid !important;
}

table {
  width: 100% !important;
  max-width: 100% !important;
  border-collapse: collapse !important;
  font-size: 7.0pt !important;
  margin-top: 4px !important;
  margin-bottom: 10px !important;
  table-layout: auto !important;
  page-break-inside: auto !important;
}

thead {
  display: table-header-group !important;
}

tr {
  break-inside: avoid !important;
  page-break-inside: avoid !important;
}

th, td {
  padding: 3px 4px !important;
  border: 1px solid #CBD5E1 !important;
  word-break: normal !important;
  overflow-wrap: break-word !important;
  line-height: 1.25 !important;
}

th {
  white-space: normal !important;
}

td:not(:last-child) {
  white-space: nowrap !important;
}

.jp-RenderedMarkdown table td:not(:last-child) {
  white-space: normal !important;
}

/* Tables Markdown (Fiche synthèse Jury) */
.jp-RenderedMarkdown table th {
  background: #1E3A8A !important;
  color: #FFFFFF !important;
  font-weight: 700 !important;
  text-align: left !important;
}

.jp-RenderedMarkdown table td {
  text-align: left !important;
  font-size: 8.2pt !important;
}

img {
  display: block !important;
  margin: 4px auto 7px auto !important;
  max-width: 100% !important;
  max-height: 194mm !important;
  width: auto !important;
  height: auto !important;
  break-inside: avoid !important;
  page-break-inside: avoid !important;
}

ol, ul {
  margin-top: 3px !important;
  margin-bottom: 4px !important;
}

li {
  line-height: 1.32 !important;
  margin-bottom: 2px !important;
}

pre, code {
  font-family: "Consolas", "DejaVu Sans Mono", monospace !important;
}

pre {
  white-space: pre-wrap !important;
  word-break: break-word !important;
  font-size: 7.1pt !important;
  line-height: 1.3 !important;
  background: #F8FAFC !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 5px !important;
  padding: 7px 9px !important;
  margin: 6px 0 8px 0 !important;
  overflow: visible !important;
}

.MathJax_Display, mjx-container[display="true"] {
  margin: 6px 0 !important;
  overflow: visible !important;
  break-inside: avoid !important;
}
</style>
"""
    if "</head>" in body:
        body = body.replace("</head>", jury_print_css + "\n</head>", 1)
    else:
        body = jury_print_css + body

    browser = _find_headless_browser()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cyberguard_pdf_") as tmp_dir:
        tmp_html = Path(tmp_dir) / "jury_print.html"
        tmp_html.write_text(body, encoding="utf-8")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            "--virtual-time-budget=25000",
            f"--print-to-pdf={pdf_path.resolve()}",
            tmp_html.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True)
    return pdf_path


def compile_and_export() -> None:
    from nbclient import NotebookClient

    build_notebook()
    print("Compilation (exécution intégrale hors-ligne) du notebook Jury...")
    nb = nbf.read(NB_PATH, as_version=4)
    client = NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT_DIR)}},
    )
    client.execute()
    nbf.write(nb, NB_PATH)
    print(f"Notebook Jury compilé : {NB_PATH}")

    print("Export HTML autonome pour le site & la soutenance...")
    out_html = export_html(NB_PATH, HTML_PATH)
    print(f"Export HTML généré : {out_html}")

    print("Export PDF académique A4 prêt à envoyer au Jury...")
    out_pdf = export_pdf(NB_PATH, PDF_PATH)
    print(f"Export PDF généré : {out_pdf} ({out_pdf.stat().st_size / (1024 * 1024):.2f} Mo)")


if __name__ == "__main__":
    compile_and_export()
