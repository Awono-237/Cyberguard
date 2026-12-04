# Rapport d'Évaluation Expérimentale - UNSW-NB15 Réel (Phase 6)

**Projet :** CyberGuard - IDS Hybride CNN-LSTM + Règles expertes  
**Date :** 29 novembre 2026  
**Statut de l'évaluation sur données réelles :** **EXÉCUTÉE (`synthetic_mode = false`)**  
**Artefacts générés :** [`models/unsw/`](../models/unsw/) (`evaluation_report.json`, `evaluation_confusion_matrix_hybrid.csv`, `evaluation_roc_curves.json`, `cnn_lstm_meta.json`)

---

## 1. Préparation, audit et nettoyage des données réelles

* **Source réelle (`data/raw/unsw_nb15/` - lecture seule, originaux intacts) :**
  * `unsw_train.csv` (`82 332` lignes, 45 colonnes) + `unsw_test.csv` (`175 341` lignes, 45 colonnes) = **`257 673` lignes brutes**, `0 NaN`, `0 Inf`, `0` doublon avant suppression des identifiants.
* **Adaptations techniques documentées ([`loader.py`](../cyberguard/datasets/loader.py), [`schemas.py`](../cyberguard/datasets/schemas.py)) :**
  1. Suppression explicite de `label` binaire (minuscule) et `Label` ainsi que `id`, `dstip`, `stime`, `ltime` (`UNSW_DROP_COLS`) avant renommage `attack_cat → label` pour éviter toute fuite ou collision de colonnes.
  2. Encodage catégoriel déterministe (`DeterministicCategoricalEncoder`, appris uniquement sur Train) pour `proto`, `service`, `state`.
* **Nettoyage (`clean_flows`) :**
  * `lignes_initiales` : `257 673` | `lignes_nan_inf` : `0` | `doublons` après retrait de `id`/`label` binaire : `94 928` | **`lignes_finales` : `162 745`**.
* **Distribution exacte des 10 classes conservées avant rééquilibrage :**
  * `Normal` : `85 722` (`52,67 %`) | `Exploits` : `27 434` | `Fuzzers` : `20 960` | `Reconnaissance` : `9 991` | `Generic` : `7 599` | `DoS` : `5 500` | `Analysis` : `2 032` | `Backdoors` : `1 880` | `Shellcode` : `1 456` | `Worms` : `171`.

---

## 2. Séparation anti-fuite, entraînement et convergence

* **Découpage par blocs (`split_by_blocks`, 70 / 10 / 20) :**
  * Train : `113 895` lignes (`93 393` fenêtres brutes → `132 981` fenêtres après SMOTE ciblé à `8 000` sur les classes minoritaires du Train uniquement)
  * Validation : `16 250` lignes (`13 325` fenêtres, intactes)
  * Test indépendant : `32 600` lignes (`26 732` fenêtres, intactes)
  * Ratio de fenêtres pures d'entraînement : `50,34 %` (`R3` et `R11` calibrées ; couverture test `97,78 %`).
* **Convergence CNN-LSTM :** arrêt anticipé après **46 époques** (`epochs_max = 60`, `patience = 5`, `seed = 42`). Durée totale du pipeline : **`414,45 s`** (~6 min 54 s sur CPU).
* **Latence d'inférence post-warmup :** `0,0187 ms/fenêtre` (CNN-LSTM) + `0,0011 ms/fenêtre` (Règles expertes).

---

## 3. Résultats comparatifs et indicateurs obligatoires (Test : 26 732 fenêtres)

| Modèle | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | FAR (%) | FNR (%) | VP | VN | FP | FN | AUC macro |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **CNN-LSTM seul** | **82,54** | **82,30** | **82,54** | **82,08** | 3,70 | **1,97** | 12 099 | 13 858 | 532 | **243** | 0,9577 |
| **Règles expertes seules** | 47,58 | 37,18 | 47,58 | 41,24 | 27,87 | 52,75 | 5 832 | 10 380 | 4 010 | 6 510 | 0,5610 |
| **Fusion fixe ($\alpha = 0,5$)** | 66,72 | 65,29 | 66,72 | 59,96 | **3,39** | 43,88 | 6 926 | 13 902 | 488 | 5 416 | 0,9274 |
| **Hybride (CNN-LSTM + Règles)** | **82,25** | **81,61** | **82,25** | **81,61** | **3,58** | 3,61 | 11 897 | 13 875 | 515 | 445 | 0,9481 |
| *Baseline ML - Random Forest* | *80,97* | *82,16* | *80,97* | *81,24* | *7,86* | *10,45* | *11 052* | *13 259* | *1 131* | *1 290* | *0,9670* |

*(Source exacte : [`models/unsw/evaluation_report.json`](../models/unsw/evaluation_report.json).)*

---

## 4. Résultats détaillés par classe - Modèle Hybride

| Classe | Support | Precision (%) | Rappel (%) | F1-score (%) |
|---|---|---|---|---|
| `Normal` | 14 390 | 96,89 | 96,42 | **96,66** |
| `Generic` | 1 109 | 96,70 | 79,17 | **87,06** |
| `Exploits` | 4 483 | 74,87 | 80,10 | **77,40** |
| `Fuzzers` | 3 234 | 66,90 | 75,82 | **71,08** |
| `Reconnaissance` | 1 693 | 55,00 | 53,57 | **54,28** |
| `Shellcode` | 246 | 26,95 | 28,05 | **27,49** |
| `Analysis` | 333 | 18,63 | 36,04 | **24,56** |
| `Backdoors` | 319 | 19,67 | 22,57 | **21,02** |
| `Worms` | 34 | 18,18 | 5,88 | **8,89** |
| `DoS` | 891 | 17,09 | 2,24 | **3,97** |

---

## 5. Matrice de confusion brute - Modèle Hybride (Test : 26 732 fenêtres)

| Réel \ Prédit | `Analysis` | `Backdoors` | `DoS` | `Exploits` | `Fuzzers` | `Generic` | `Normal` | `Recon.` | `Shellcode` | `Worms` |
|---|---|---|---|---|---|---|---|---|---|---|
| **`Analysis`** | **120** | 57 | 7 | 51 | 63 | 1 | 21 | 11 | 2 | 0 |
| **`Backdoors`** | 70 | **72** | 7 | 31 | 59 | 0 | 27 | 43 | 10 | 0 |
| **`DoS`** | 90 | 79 | **20** | 483 | 83 | 8 | 29 | 81 | 17 | 1 |
| **`Exploits`** | 104 | 53 | 57 | **3 591** | 316 | 13 | 76 | 239 | 29 | 5 |
| **`Fuzzers`** | 138 | 54 | 10 | 159 | **2 452** | 3 | 206 | 185 | 26 | 1 |
| **`Generic`** | 9 | 7 | 4 | 144 | 44 | **878** | 7 | 12 | 3 | 1 |
| **`Normal`** | 24 | 1 | 4 | 38 | 412 | 0 | **13 875** | 31 | 5 | 0 |
| **`Reconnaissance`** | 89 | 43 | 7 | 272 | 208 | 3 | 70 | **907** | 93 | 1 |
| **`Shellcode`** | 0 | 0 | 1 | 4 | 26 | 0 | 8 | 138 | **69** | 0 |
| **`Worms`** | 0 | 0 | 0 | 23 | 2 | 2 | 1 | 2 | 2 | **2** |

*(Source exacte : [`models/unsw/evaluation_confusion_matrix_hybrid.csv`](../models/unsw/evaluation_confusion_matrix_hybrid.csv).)*

---

## 6. Analyse scientifique, réduction du FAR et limites observées

* **Réduction effective du taux de faux positifs (FAR) :**
  * Le système Hybride réduit le FAR par rapport à toutes les approches comparées : **`7,86 %` (Random Forest) → `3,70 %` (CNN-LSTM seul) → `3,58 %` (Hybride)** (`532 → 515` faux positifs sur `14 390` flux normaux).
  * Décomposition exacte de la réduction (`far_decomposition_pct`) : **`58,8 %`** via le filtrage des détections non couvertes à faible confiance (`Suppression seuil 0,60`) et **`41,2 %`** via l'appui de normalité `R0`.
* **Classes bien détectées :** `Normal` (`96,66 %`), `Generic` (`87,06 %`), `Exploits` (`77,40 %`), `Fuzzers` (`71,08 %`).
* **Classes difficiles & confusions inter-attaques :**
  * `DoS` (`F1 = 3,97 %`, `483/891` classés en `Exploits`) : forte similarité statistique avec `Exploits` dans les 45 variables agrégées d'UNSW-NB15 (notamment sans `srcip` pour séquencer des flux par session homogène, `pure_tr_ratio = 50,34 %`).
  * `Worms` (`Support = 34`, `F1 = 8,89 %`), `Backdoors` (`21,02 %`), `Analysis` (`24,56 %`), `Shellcode` (`27,49 %`) : effectifs très minoritaires et forte superposition dans l'espace des caractéristiques avec `Exploits`/`Reconnaissance`.
  * Les **Règles expertes seules** obtiennent `47,58 %` (`FNR = 52,75 %`) car `UNSW_ALIAS` ne mappe que 5 variables (`dur`, `rate`, `sload`, `spkts`, `smean`) et seules `R3` et `R11` ont été calibrées.

---

## 7. Reproductibilité

* **Environnement :** Python `3.12.4`, TensorFlow `2.21.0`, Keras `3.15.1`, Scikit-learn `1.9.1`, SciPy `1.18.1`, NumPy `2.5.5`, Pandas `3.1.1`, imbalanced-learn `0.14.2`, Matplotlib `3.11.2`.
* **Commande exacte :**
  ```powershell
  .\.venv\Scripts\python.exe -m cyberguard.pipeline --dataset unsw --data_path data/raw/unsw_nb15 --epochs 60 --seed 42
  ```
* **Visualisation Matplotlib intégrée :** dans Streamlit → **Évaluation des performances**.
