# Rapport d'Évaluation Expérimentale — CICIDS2017 (Phase 6)

**Projet :** CyberGuard — IDS Hybride CNN-LSTM + Règles expertes  
**Date :** 28 novembre 2026  
**Statut de l'évaluation sur données réelles :** **NON EXÉCUTÉE — DATASET ABSENT**  
**Preuve d'audit :** [`reports/phase6/audit_cicids.json`](../reports/phase6/audit_cicids.json)

---

## 1. Constat de disponibilité et préparation du dataset

L'audit automatisé exécuté via [`scripts/run_phase6_evaluation.py`](../scripts/run_phase6_evaluation.py) (`--audit_only`) confirme qu'**aucun fichier CSV réel de CICIDS2017 n'est disponible** sur le poste dans `data/raw/cicids2017/` (le dossier `data/raw/` ne contient que `.gitkeep`).

> **Conformité scientifique :** Aucun résultat sur le trafic réel CICIDS2017 n'a été inventé ni extrapolé. Ce document formalise le **protocole expérimental reproductible** prêt à être exécuté dès le dépôt des fichiers CSV authentiques.

### 1.1 Fichiers attendus (sans modification des originaux)

Placer les 8 fichiers CSV officiels `MachineLearningCVE/*.csv` (lecture seule, jamais altérés sur disque) dans `data/raw/cicids2017/` :

- `Monday-WorkingHours.pcap_ISCX.csv`
- `Tuesday-WorkingHours.pcap_ISCX.csv`
- `Wednesday-workingHours.pcap_ISCX.csv`
- `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
- `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`
- `Friday-WorkingHours-Morning.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

### 1.2 Opérations de vérification, nettoyage et transformation documentées

Le module validé [`cyberguard/datasets/loader.py`](../cyberguard/datasets/loader.py) (`load_cicids`) et [`cyberguard/datasets/preprocessing.py`](../cyberguard/datasets/preprocessing.py) exécutent les étapes déterministes suivantes sur une copie en mémoire :

1. **Normalisation des en-têtes** : suppression des espaces parasites (`col.strip()`), suppression des colonnes dupliquées suffixées `.1` (ex. `Fwd Header Length.1`).
2. **Suppression des colonnes fuyantes (`CICIDS_LEAKAGE_COLS`)** : exclusion de `Flow ID`, `Destination IP`, `Dst IP`, `Timestamp`, `Source Port`, `Src Port` afin d'empêcher toute mémorisation d'identifiants de session ou d'horodatage. Extraction optionnelle de l'IP source sous `src_id` uniquement pour regrouper les blocs de session.
3. **Normalisation des labels (`CICIDS_CLASSES`)** : remplacement du caractère mal encodé `\ufffd` (`latin1`) par `-` et filtrage sur les 8 classes cibles (`BENIGN`, `DoS Hulk`, `PortScan`, `DDoS`, `DoS GoldenEye`, `FTP-Patator`, `SSH-Patator`, `Bot`).
4. **Nettoyage (`clean_flows`)** : remplacement de `±Inf` par `NaN`, suppression des lignes incomplètes (`dropna`) et déduplication exacte (`drop_duplicates`), avec journalisation exacte des compteurs (`lignes_initiales`, `lignes_nan_inf`, `doublons`, `lignes_finales`).

---

## 2. Protocole d'entraînement et garanties anti-fuite

Le script [`scripts/run_phase6_evaluation.py`](../scripts/run_phase6_evaluation.py) applique et vérifie explicitement les invariants suivants :

| Étape | Ensemble utilisé | Contrôle anti-fuite |
|---|---|---|
| Regroupement & Partitionnement (`assign_session_blocks`, `split_by_blocks`) | Tout le dataset nettoyé (`src_id` ou blocs contigus de 50 flux) | Découpage strict par blocs **70 % Train / 10 % Validation / 20 % Test** avec assertion `isdisjoint` entre `b_tr`, `b_va`, `b_te` |
| Encodage & Normalisation (`DeterministicCategoricalEncoder`, `MinMaxScaler`) | **Train uniquement** | Paramètres appris exclusivement sur `i_tr`, puis appliqués à `i_va` et `i_te` |
| Sélection de variables (`select_features`) | **Train uniquement** | Consensus 2/3 (`MI` + `RandomForest`/`XGBoost` + `RFE`) sur 32 variables cibles calculé sur `i_tr` |
| Fenêtrage (`make_windows`, `W = 10`) | Intra-bloc séparé | Aucune fenêtre ne chevauche deux blocs ni deux ensembles |
| Rééquilibrage (`rebalance_windows` + `SMOTE`) | **Train fenêtré uniquement** | Sous-échantillonnage de la classe majoritaire (plafond 750 000) puis SMOTE sur `W_tr_raw` ; `W_va` et `W_te` restent strictement inchangés |
| Calibration des règles (`ExpertRuleEngine.calibrate`) | **Train pur uniquement** (`pure_tr`) | Calibration statistique de `R1`–`R8` et `R0` sans jamais lire `Validation` ni `Test` |
| Fusion adaptative (`AdaptiveFusion.fit`) | **Validation uniquement** | Optimisation L-BFGS-B des paramètres $\beta$ sur `W_va` |
| Évaluation finale (`compare_approaches`) | **Test indépendant uniquement** | Mesure séparée de **CNN-LSTM seul**, **Règles expertes seules** et **Hybride** sur `W_te` |

---

## 3. Grille des indicateurs obligatoires (Données réelles — En attente)

Lorsque les CSV réels seront déposés dans `data/raw/cicids2017/`, le script générera automatiquement dans `reports/phase6/cicids/` les tableaux complets suivants :

### 3.1 Tableau comparatif global — CICIDS2017 réel

| Modèle | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | FAR (%) | FNR (%) | AUC macro | Entraînement (s) | Inférence (ms/fenêtre) |
|---|---|---|---|---|---|---|---|---|---|
| **CNN-LSTM seul** | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* |
| **Règles expertes seules** | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* |
| **Système Hybride (CNN-LSTM + Règles)** | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* | *En attente CSV* |

*Fichier exporté à l'exécution réelle :* `reports/phase6/cicids/comparison_summary.csv`.

### 3.2 Matrices de confusion et résultats détaillés par classe

À l'exécution sur les CSV réels, les matrices multiclasses complètes ($8 \times 8$) et les rapports par classe (`Support`, `Precision (%)`, `Rappel (%)`, `F1 (%)`) sont exportés séparément pour chaque modèle :

- `reports/phase6/cicids/confusion_matrix_cnn_lstm.csv` et `per_class_cnn_lstm.csv`
- `reports/phase6/cicids/confusion_matrix_rules.csv` et `per_class_rules.csv`
- `reports/phase6/cicids/confusion_matrix_hybrid.csv` et `per_class_hybrid.csv`

---

## 4. Limites expérimentales connues avant passage sur données réelles

1. **Absence des CSV réels sur l'environnement** : aucune mesure empirique réelle sur la variabilité inter-jours (`Monday` → `Friday`) ni sur la dérive de trafic n'est encore observable.
2. **Déséquilibre extrême de CICIDS2017 réel** : certaines classes comme `Bot` (1 966 flux bruts attendus) ou `SSH-Patator` / `FTP-Patator` exposent à des confusions si les ports ou intervalles d'IAT varient entre jours.
3. **Coût temporel sur ~2,83 M de flux** : l'entraînement sur CPU (`TensorFlow 2.21.0`) et la sélection de variables par consensus (`RandomForest` 300 arbres + `RFE`) nécessiteront une mesure exacte de durée sur la volumétrie réelle complète.
4. **Règles expertes multi-conditions (`R4`/`R5`)** : sur des flux synthétiques, `FTP-Patator` et `SSH-Patator` présentent déjà des chevauchements statistiques ; ce point devra être vérifié sur les captures CICIDS2017 réelles sans ajustement a posteriori sur le test.

---

## 5. Reproductibilité

### 5.1 Versions logicielles et hyperparamètres vérifiés (`reports/phase6/environment_metadata.json`)

- **Python :** `3.12.4`
- **TensorFlow / Keras :** `2.21.0` / `3.15.1`
- **Scikit-learn / SciPy :** `1.9.1` / `1.18.1`
- **NumPy / Pandas / imbalanced-learn :** `2.5.5` / `3.1.1` / `0.14.2`
- **Paramètres (`DEFAULT_CFG`) :** `seed=42`, `window=10`, `split=(0.70, 0.10, 0.20)`, `batch_size=256`, `lr=0.001`, `patience=5`, `max_epochs=60`, `n_features_cicids=32`.

### 5.2 Commandes exactes de reproduction

```powershell
# 1. Vérifier l'intégrité des CSV CICIDS2017 sans entraîner ni modifier les originaux
.\.venv\Scripts\python.exe scripts/run_phase6_evaluation.py --dataset cicids --audit_only

# 2. Exécuter l'entraînement et l'évaluation complète CICIDS2017 (exports CSV + JSON)
.\.venv\Scripts\python.exe scripts/run_phase6_evaluation.py --dataset cicids --cicids_dir data/raw/cicids2017 --epochs 60 --seed 42
```

---

## Annexe technique — Référence synthétique `--demo` (NON représentative du trafic réel)

Pour validation technique du pipeline uniquement, les artefacts générés en mode synthétique (`synthetic_mode: true`, `n_test = 4 567` fenêtres, [`models/cicids/evaluation_report.json`](../models/cicids/evaluation_report.json)) montrent :

- **CNN-LSTM seul :** `Accuracy = 97,83 %`, `F1 = 97,81 %`, `FAR = 0,06 %`, `FNR = 0,00 %` (`0,0312 ms/fenêtre`)
- **Règles expertes seules :** `Accuracy = 84,94 %`, `F1 = 85,06 %`, `FAR = 0,11 %`, `FNR = 24,54 %` (`0,0011 ms/fenêtre`)
- **Hybride :** `Accuracy = 97,83 %`, `F1 = 97,80 %`, `FAR = 0,06 %`, `FNR = 0,14 %` (`VP=2 792, VN=1 770, FP=1, FN=4`)
- **Limites observées dès le test synthétique :** confusion entre `FTP-Patator` (`F1 = 86,42 %`) et `SSH-Patator` (`F1 = 83,45 %`, `Rappel = 74,62 %`).

> *Ces chiffres synthétiques servent uniquement de contrôle logiciel de non-régression et ne constituent en aucun cas une évaluation scientifique sur CICIDS2017 réel.*
