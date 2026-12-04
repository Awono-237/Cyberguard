# Rapport d'Évaluation Expérimentale - CICIDS2017 Réel (Phase 6)

**Projet :** CyberGuard - IDS Hybride CNN-LSTM + Règles expertes  
**Date :** 29 novembre 2026  
**Statut de l'évaluation sur données réelles :** **EXÉCUTÉE (`synthetic_mode = false`)**  
**Artefacts générés :** [`models/cicids/`](../models/cicids/) (`evaluation_report.json`, `evaluation_confusion_matrix_hybrid.csv`, `evaluation_roc_curves.json`, `cnn_lstm_meta.json`)

---

## 1. Préparation, audit et nettoyage des données réelles

* **Source réelle (`data/raw/cicids2017/` - lecture seule, originaux intacts) :** 8 fichiers `.parquet` (`*-no-metadata.parquet`) totalisant **`2 313 810` lignes** brutes sur 78 colonnes (`0 NaN`, `0 Inf`, `0` doublon interne par fichier).
* **Adaptations techniques documentées ([`loader.py`](../cyberguard/datasets/loader.py)) :**
  1. Prise en charge de la lecture Parquet (`pyarrow`) en complément des CSV.
  2. Normalisation du label normal `Benign → BENIGN` et alignement des colonnes `Packet Length Min → Min Packet Length` et `Init Fwd Win Bytes → Init_Win_bytes_forward` (schéma `-no-metadata` dépourvu d'IP source/destination, ports et horodatage).
  3. Filtrage sur les 8 classes cibles (`CICIDS_CLASSES`) : **`2 301 007` lignes initiales** retenues.
* **Nettoyage (`clean_flows`) :**
  * `lignes_initiales` : `2 301 007` | `lignes_nan_inf` : `0` | `doublons` inter-fichiers supprimés : `82 004` | **`lignes_finales` : `2 219 003`**.
* **Distribution exacte des classes conservées avant rééquilibrage :**
  * `BENIGN` : `1 895 314` (`85,41 %`) | `DoS Hulk` : `172 846` | `DDoS` : `128 014` | `DoS GoldenEye` : `10 286` | `FTP-Patator` : `5 931` | `SSH-Patator` : `3 219` | `PortScan` : `1 956` | `Bot` : `1 437`.

---

## 2. Séparation anti-fuite, entraînement et convergence

* **Découpage par blocs (`split_by_blocks`, 70 / 10 / 20) :**
  * Train : `1 553 253` lignes (`1 273 668` fenêtres brutes → `1 024 047` fenêtres après cap `BENIGN` à `750 000` et SMOTE à `20 000` par classe minoritaire sur le Train uniquement)
  * Validation : `221 900` lignes (`181 958` fenêtres, intactes)
  * Test indépendant : `443 850` lignes (`363 957` fenêtres, intactes)
  * Ratio de fenêtres pures d'entraînement pour calibration des règles : `91,88 %` (`R1`, `R2`, `R3`, `R4`, `R7`, `R8` calibrées ; couverture test `96,92 %`).
* **Convergence CNN-LSTM :** arrêt anticipé après **21 époques** (`epochs_max = 60`, `patience = 5`, `seed = 42`). Durée totale du pipeline (prétraitement + sélection 32 variables + entraînement + fusion + évaluation) : **`1 648,55 s`** (~27 min 28 s sur CPU).
* **Latence d'inférence post-warmup :** `0,0169 ms/fenêtre` (CNN-LSTM) + `0,0016 ms/fenêtre` (Règles expertes).

---

## 3. Résultats comparatifs et indicateurs obligatoires (Test : 363 957 fenêtres)

| Modèle | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | FAR (%) | FNR (%) | VP | VN | FP | FN | AUC macro |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **CNN-LSTM seul** | **99,65** | 99,64 | **99,65** | **99,64** | **0,19** | 1,28 | 52 142 | 310 547 | 592 | 676 | **0,9954** |
| **Règles expertes seules** | 50,40 | 85,85 | 50,40 | 60,45 | 53,51 | 18,92 | 42 827 | 144 651 | 166 488 | 9 991 | 0,6173 |
| **Fusion fixe ($\alpha = 0,5$)** | 99,36 | 99,50 | 99,36 | 99,41 | 0,46 | 1,41 | 52 072 | 309 699 | 1 440 | 746 | 0,9643 |
| **Hybride (CNN-LSTM + Règles)** | **99,65** | 99,64 | **99,65** | **99,64** | **0,19** | **1,27** | 52 148 | 310 534 | 605 | **670** | 0,9798 |
| *Baseline ML - Random Forest* | *99,82* | *99,84* | *99,82* | *99,83* | *0,09* | *0,60* | *52 502* | *310 847* | *292* | *316* | *0,9981* |

*(Source exacte : [`models/cicids/evaluation_report.json`](../models/cicids/evaluation_report.json).)*

---

## 4. Résultats détaillés par classe - Modèle Hybride

| Classe | Support | Precision (%) | Rappel (%) | F1-score (%) |
|---|---|---|---|---|
| `BENIGN` | 311 139 | 99,78 | 99,81 | **99,80** |
| `DDoS` | 20 432 | 99,93 | 99,78 | **99,86** |
| `DoS Hulk` | 28 622 | 99,08 | 99,41 | **99,25** |
| `DoS GoldenEye` | 1 633 | 97,71 | 96,51 | **97,10** |
| `SSH-Patator` | 533 | 97,96 | 90,24 | **93,95** |
| `FTP-Patator` | 947 | 91,35 | 87,01 | **89,13** |
| `PortScan` | 368 | 68,82 | 63,59 | **66,10** |
| `Bot` | 283 | 60,42 | 61,48 | **60,95** |

---

## 5. Matrice de confusion brute - Modèle Hybride (Test : 363 957 fenêtres)

| Réel \ Prédit | `BENIGN` | `Bot` | `DDoS` | `DoS GoldenEye` | `DoS Hulk` | `FTP-Patator` | `PortScan` | `SSH-Patator` |
|---|---|---|---|---|---|---|---|---|
| **`BENIGN`** | **310 534** | 114 | 14 | 34 | 249 | 78 | 106 | 10 |
| **`Bot`** | 109 | **174** | 0 | 0 | 0 | 0 | 0 | 0 |
| **`DDoS`** | 44 | 0 | **20 388** | 0 | 0 | 0 | 0 | 0 |
| **`DoS GoldenEye`** | 44 | 0 | 0 | **1 576** | 13 | 0 | 0 | 0 |
| **`DoS Hulk`** | 165 | 0 | 0 | 3 | **28 454** | 0 | 0 | 0 |
| **`FTP-Patator`** | 123 | 0 | 0 | 0 | 0 | **824** | 0 | 0 |
| **`PortScan`** | 134 | 0 | 0 | 0 | 0 | 0 | **234** | 0 |
| **`SSH-Patator`** | 51 | 0 | 0 | 0 | 1 | 0 | 0 | **481** |

*(Source exacte : [`models/cicids/evaluation_confusion_matrix_hybrid.csv`](../models/cicids/evaluation_confusion_matrix_hybrid.csv).)*

---

## 6. Analyse scientifique et limites observées

* **Classes très bien détectées :** `DDoS` (`F1 = 99,86 %`), `BENIGN` (`99,80 %`), `DoS Hulk` (`99,25 %`), `DoS GoldenEye` (`97,10 %`), `SSH-Patator` (`93,95 %`), `FTP-Patator` (`89,13 %`).
* **Classes moins bien détectées & faux négatifs :** `Bot` (`F1 = 60,95 %`, `109/283` classés `BENIGN`) et `PortScan` (`F1 = 66,10 %`, `134/368` classés `BENIGN`). Cela s'explique directement par le schéma **`-no-metadata`** des fichiers Parquet : l'absence de `Destination Port` et `Source IP` prive `Bot`, `PortScan` et les règles `R1`/`R4`-`R6` de leur discriminant port/session principal (contrairement aux CSV complets `MachineLearningCVE`).
* **Règles expertes seules & FAR :** les règles seules sur `-no-metadata` atteignent `FAR = 53,51 %` (`166 488` faux positifs) à cause de l'absence de `Destination Port` (qui rend `R4` trop permissive sur les ports quelconques), mais **la fusion adaptative apprise sur Validation (`beta = [1.7724, 1.7692, 1.4341, 0.0082]`) ramène le FAR de `53,51 %` (règles seules) à `0,1944 %`**, tout en diminuant légèrement les faux négatifs du CNN-LSTM seul (`676 → 670`).

---

## 7. Reproductibilité

* **Environnement :** Python `3.12.4`, TensorFlow `2.21.0`, Keras `3.15.1`, Scikit-learn `1.9.1`, SciPy `1.18.1`, NumPy `2.5.5`, Pandas `3.1.1`, imbalanced-learn `0.14.2`, Matplotlib `3.11.2`.
* **Commande exacte de reproduction :**
  ```powershell
  .\.venv\Scripts\python.exe -m cyberguard.pipeline --dataset cicids --data_path data/raw/cicids2017 --epochs 60 --seed 42
  ```
* **Visualisation Matplotlib intégrée :** dans Streamlit → **Évaluation des performances** (toutes courbes générées par [`charts.py`](../cyberguard/dashboard/charts.py)).
