# Rapport d'Évaluation Expérimentale — UNSW-NB15 (Phase 6)

**Projet :** CyberGuard — IDS Hybride CNN-LSTM + Règles expertes  
**Date :** 28 novembre 2026  
**Statut de l'évaluation sur données réelles :** **NON EXÉCUTÉE — DATASET ABSENT**  
**Preuve d'audit :** [`reports/phase6/audit_unsw.json`](../reports/phase6/audit_unsw.json)

---

## 1. Constat de disponibilité et préparation du dataset

L'audit automatisé exécuté via [`scripts/run_phase6_evaluation.py`](../scripts/run_phase6_evaluation.py) (`--audit_only`) confirme qu'**aucun fichier CSV réel d'UNSW-NB15 n'est disponible** dans `data/raw/unsw_nb15/` (le dossier `data/raw/` ne contient que `.gitkeep`).

> **Conformité scientifique :** Aucun score sur UNSW-NB15 réel n'a été fabriqué. Ce document établit le protocole complet, la traçabilité des transformations et les limites architecturales spécifiques à UNSW-NB15 en attente des fichiers CSV authentiques.

### 1.1 Fichiers attendus (sans modification des originaux)

Placer les fichiers CSV officiels dans `data/raw/unsw_nb15/` :

- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`

### 1.2 Opérations de vérification, nettoyage et transformation documentées

Les modules validés [`cyberguard/datasets/loader.py`](../cyberguard/datasets/loader.py) (`load_unsw`) et [`cyberguard/datasets/preprocessing.py`](../cyberguard/datasets/preprocessing.py) appliquent en mémoire les étapes suivantes :

1. **Normalisation des colonnes et des labels (`UNSW_CLASSES`)** : sélection de `attack_cat`, remplacement des valeurs vides par `Normal`, harmonisation `Backdoor -> Backdoors`, filtrage sur les 10 classes (`Normal`, `Exploits`, `Fuzzers`, `Generic`, `DoS`, `Reconnaissance`, `Analysis`, `Backdoors`, `Shellcode`, `Worms`).
2. **Suppression des colonnes à risque de fuite (`UNSW_DROP_COLS`)** : suppression de `id`, `Label` (binaire redondant), `dstip`, `stime`, `ltime`, `attack_cat` après extraction de `label`. Renommage optionnel de `srcip` vers `src_id` pour le regroupement par blocs.
3. **Encodage catégoriel déterministe (`DeterministicCategoricalEncoder`)** : sur UNSW-NB15 réel, les colonnes non numériques (`proto`, `service`, `state`) sont encodées exclusivement d'après le vocabulaire du Train (one-hot si cardinalité $\le 15$, sinon hachage CRC32 déterministe sur 16 buckets).
4. **Nettoyage (`clean_flows`)** : remplacement de `±Inf` par `NaN`, suppression des lignes incomplètes (`dropna`) et suppression des doublons exacts (`drop_duplicates`), sans modification des fichiers sources.

---

## 2. Protocole d'entraînement et garanties anti-fuite

Le protocole exécuté par [`scripts/run_phase6_evaluation.py`](../scripts/run_phase6_evaluation.py) impose :

1. **Partitionnement par blocs de session (70 % Train / 10 % Validation / 20 % Test)** via `assign_session_blocks` + `split_by_blocks` et vérification `assert isdisjoint(...)` sur les identifiants de blocs.
2. **Transformation ajustée sur Train uniquement** : `DeterministicCategoricalEncoder`, `MinMaxScaler`, et sélection de 30 variables par consensus 2/3 (`MI` + `RandomForest`/`XGBoost` + `RFE`).
3. **Fenêtrage strictement intra-bloc (`W = 10`)** : aucune fenêtre glissante ne mélange deux blocs différents.
4. **SMOTE sur Train uniquement** (`rebalance_windows`, plafond majoritaire `900 000`, seuil `8 000` et suréchantillonnage ciblé pour classes rares `< 0,05 %`). Validation et Test restent non rééquilibrés.
5. **Calibration des règles expertes sur Train pur (`pure_tr`)** et optimisation de `AdaptiveFusion` sur **Validation uniquement**.
6. **Évaluation séparée sur Test indépendant** de **CNN-LSTM seul**, **Règles expertes seules** et **Système Hybride**.

---

## 3. Grille des indicateurs obligatoires (Données réelles — En attente)

### 3.1 Tableau comparatif global — UNSW-NB15 réel

| Modèle | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | FAR (%) | FNR (%) | AUC macro | Entraînement (s) | Inférence (ms/fenêtre) |
|---|---|---|---|---|---|---|---|---|---|
| **CNN-LSTM seul** | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* |
| **Règles expertes seules** | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* |
| **Système Hybride (CNN-LSTM + Règles)** | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* |

*Fichier exporté à l'exécution réelle :* `reports/phase6/unsw/comparison_summary.csv`.

### 3.2 Matrices de confusion et résultats détaillés par classe

À l'exécution sur les CSV réels, les matrices multiclasses ($10 \times 10$) et métriques par classe (`Support`, `Precision (%)`, `Rappel (%)`, `F1 (%)`) seront générées séparément dans `reports/phase6/unsw/` :

- `confusion_matrix_cnn_lstm.csv` et `per_class_cnn_lstm.csv`
- `confusion_matrix_rules.csv` et `per_class_rules.csv`
- `confusion_matrix_hybrid.csv` et `per_class_hybrid.csv`

---

## 4. Limites expérimentales et structurelles spécifiques à UNSW-NB15

1. **Absence des CSV réels sur l'environnement** : aucune mesure réelle n'a encore pu être collectée.
2. **Couverture partielle des règles expertes sur UNSW-NB15 (`RULE_SPEC` et `UNSW_ALIAS`)** :
   - Sur 10 classes UNSW-NB15, seules 3 attaques disposent de règles dédiées calibrables via `UNSW_ALIAS` (`Reconnaissance` `R9`, `DoS` `R10`, `Exploits` `R11`, plus `R3` DoS lent).
   - 6 classes (`Fuzzers`, `Generic`, `Analysis`, `Backdoors`, `Shellcode`, `Worms`) ne disposent pas de règle explicite dans `RULE_SPEC` (car UNSW-NB15 CSV `training/testing-set` ne fournit pas `Destination Port` ni les drapeaux TCP détaillés dans `UNSW_ALIAS`, limité à `dur`, `rate`, `sload`, `spkts`, `smean`).
3. **Classes ultra-minoritaires (`Worms`, `Shellcode`, `Backdoors`, `Analysis`)** : même avec SMOTE en espace fenêtres, la très faible représentation d'origine rend le rappel sur ces classes difficile et très sensible au découpage par blocs.

---

## 5. Reproductibilité

### 5.1 Versions logicielles et paramètres (`reports/phase6/environment_metadata.json`)

- **Python :** `3.12.4` | **TensorFlow / Keras :** `2.21.0` / `3.15.1`
- **Scikit-learn / SciPy :** `1.9.1` / `1.18.1` | **imbalanced-learn :** `0.14.2`
- **Paramètres (`DEFAULT_CFG`) :** `seed=42`, `window=10`, `split=(0.70, 0.10, 0.20)`, `batch_size=256`, `lr=0.001`, `patience=5`, `max_epochs=60`, `n_features_unsw=30`.

### 5.2 Commandes exactes de reproduction

```powershell
# 1. Audit lecture seule des CSV UNSW-NB15
.\.venv\Scripts\python.exe scripts/run_phase6_evaluation.py --dataset unsw --audit_only

# 2. Entraînement et évaluation complète UNSW-NB15
.\.venv\Scripts\python.exe scripts/run_phase6_evaluation.py --dataset unsw --unsw_dir data/raw/unsw_nb15 --epochs 60 --seed 42
```

---

## Annexe technique — Référence synthétique `--demo` (NON représentative du trafic réel)

À titre de contrôle logiciel uniquement (`synthetic_mode: true`, `n_test = 4 238` fenêtres, [`models/unsw/evaluation_report.json`](../models/unsw/evaluation_report.json)) :

- **CNN-LSTM seul :** `Accuracy = 96,67 %`, `F1 = 96,11 %`, `FAR = 0,00 %`, `FNR = 0,00 %` (`0,0338 ms/fenêtre`)
- **Règles expertes seules :** `Accuracy = 61,82 %`, `F1 = 51,22 %`, `FAR = 0,00 %`, `FNR = 65,54 %` (`0,0014 ms/fenêtre`, couverture `61,07 %`)
- **Hybride :** `Accuracy = 96,30 %`, `F1 = 95,63 %`, `FAR = 0,00 %`, `FNR = 1,04 %` (`VP=2 381, VN=1 832, FP=0, FN=25`)
- **Faiblesses identifiées sur synthétique :** `Worms` obtient `0,00 %` (`Support = 71`), et `Reconnaissance` (`F1 = 86,59 %`) / `Fuzzers` (`F1 = 87,42 %`) / `Analysis` (`F1 = 89,47 %`) montrent des confusions inter-classes.

> *Ces résultats synthétiques valident uniquement l'exécution technique du code et ne représentent pas les performances sur UNSW-NB15 réel.*
