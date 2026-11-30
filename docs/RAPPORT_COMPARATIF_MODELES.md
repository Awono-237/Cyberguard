# Rapport Comparatif des Modèles — CICIDS2017 vs UNSW-NB15 Réels (Phase 6)

**Projet :** CyberGuard — IDS Hybride CNN-LSTM + Règles expertes  
**Date :** 29 novembre 2026  
**Statut :** **Évaluation réelle complète exécutée sur les deux jeux de données (`synthetic_mode = false`)**

---

## 1. Synthèse des résultats expérimentaux réels

Les deux jeux de données présents dans `data/raw/` (`2 313 810` lignes Parquet pour CICIDS2017 ; `257 673` lignes CSV pour UNSW-NB15) ont été évalués selon le même protocole anti-fuite (`seed = 42`, `window = 10`, découpage par blocs 70/10/20, SMOTE et calibration uniquement sur Train, fusion L-BFGS-B sur Validation, évaluation finale sur Test indépendant).

| Dataset réel | Modèle | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | FAR (%) | FNR (%) | AUC macro | Durée totale (s) | Inférence (ms/fen.) |
|---|---|---|---|---|---|---|---|---|---|---|
| **CICIDS2017** (`363 957` fen.) | CNN-LSTM seul | **99,65** | 99,64 | **99,65** | **99,64** | **0,19** | 1,28 | **0,9954** | — | 0,0169 |
| **CICIDS2017** (`363 957` fen.) | Règles expertes seules | 50,40 | 85,85 | 50,40 | 60,45 | 53,51 | 18,92 | 0,6173 | — | 0,0016 |
| **CICIDS2017** (`363 957` fen.) | Fusion fixe ($\alpha = 0,5$) | 99,36 | 99,50 | 99,36 | 99,41 | 0,46 | 1,41 | 0,9643 | — | — |
| **CICIDS2017** (`363 957` fen.) | **Hybride (CNN-LSTM + Règles)** | **99,65** | 99,64 | **99,65** | **99,64** | 0,19 | **1,27** | 0,9798 | **1 648,55** | 0,0185 |
| **CICIDS2017** (`363 957` fen.) | *Baseline Random Forest* | *99,82* | *99,84* | *99,82* | *99,83* | *0,09* | *0,60* | *0,9981* | — | — |
| **UNSW-NB15** (`26 732` fen.) | CNN-LSTM seul | **82,54** | **82,30** | **82,54** | **82,08** | 3,70 | **1,97** | 0,9577 | — | 0,0187 |
| **UNSW-NB15** (`26 732` fen.) | Règles expertes seules | 47,58 | 37,18 | 47,58 | 41,24 | 27,87 | 52,75 | 0,5610 | — | 0,0011 |
| **UNSW-NB15** (`26 732` fen.) | Fusion fixe ($\alpha = 0,5$) | 66,72 | 65,29 | 66,72 | 59,96 | **3,39** | 43,88 | 0,9274 | — | — |
| **UNSW-NB15** (`26 732` fen.) | **Hybride (CNN-LSTM + Règles)** | 82,25 | 81,61 | 82,25 | 81,61 | **3,58** | 3,61 | 0,9481 | **414,45** | 0,0198 |
| **UNSW-NB15** (`26 732` fen.) | *Baseline Random Forest* | *80,97* | *82,16* | *80,97* | *81,24* | *7,86* | *10,45* | *0,9670* | — | — |

---

## 2. Comparaison critique entre CICIDS2017 et UNSW-NB15

1. **Écart net de difficulté entre les deux jeux (`99,65 %` vs `82,25 %`) :**
   * Sur **CICIDS2017** (8 classes, dominées par `BENIGN` `85,4 %`, `DoS Hulk`, `DDoS`), le CNN-LSTM et l'Hybride dépassent `99,6 %` d'Exactitude/F1 avec seulement `0,19 %` de FAR, grâce à la séparation nette des rafales volumétriques et à une pureté élevée des blocs d'entraînement (`91,88 %`).
   * Sur **UNSW-NB15** (10 classes dont plusieurs familles exploit/évasion très proches comme `Exploits`, `DoS`, `Analysis`, `Backdoors`, `Shellcode`, `Worms` sans IP source), la pureté des blocs glissants tombe à `50,34 %`, ce qui explique l'Accuracy plus réaliste autour de `82,2 %–82,5 %` et la difficulté sur `DoS` (`F1 = 3,97 %`) et `Worms` (`F1 = 8,89 %`).
2. **Apport et limites des règles expertes + fusion adaptative :**
   * Utilisées **seules**, les règles expertes dégradent fortement la précision (`FAR = 53,51 %` sur CICIDS2017 sans `Destination Port` ; `FNR = 52,75 %` sur UNSW-NB15 faute de règles pour 8 classes sur 10).
   * La **fusion adaptative** corrige cette faiblesse par rapport à une fusion fixe (`99,36 % → 99,65 %` sur CICIDS2017 ; `66,72 % → 82,25 %` sur UNSW-NB15).
   * Sur **UNSW-NB15**, le système hybride réduit effectivement le **FAR** par rapport au **CNN-LSTM seul** (`3,70 % → 3,58 %`) et le divise par plus de deux par rapport au **Random Forest** (`7,86 % → 3,58 %`, contribution `58,8 %` par suppression à confiance < 0,60 et `41,2 %` par `R0`).
   * Sur **CICIDS2017**, `Random Forest` (sur le dernier flux) atteint `99,82 %` (`FAR = 0,09 %`) et le CNN-LSTM atteint `99,65 %` (`FAR = 0,19 %`) ; l'hybride conserve le même niveau (`99,65 %`) et réduit légèrement les faux négatifs (`676 → 670`).

---

## 3. Graphiques Matplotlib générés sur le dashboard

Tous les graphiques correspondants sont rendus dynamiquement via **Matplotlib** dans [`cyberguard/dashboard/charts.py`](../cyberguard/dashboard/charts.py) sur le dashboard Streamlit (`app.py` → **Évaluation des performances** & **Tableau de bord**) :
- Distribution des classes à l'échelle logarithmique avant rééquilibrage (`CICIDS2017` et `UNSW-NB15`) et comparaison Train avant/après SMOTE ;
- Courbes de convergence entraînement / validation (Exactitude et Perte) ;
- Matrices de confusion normalisées par ligne (`%`) du modèle hybride ;
- Courbes ROC moyennées (macro) et AUC ;
- Comparaison Exactitude & F1-score multi-modèles et graphique de réduction/décomposition du FAR.
