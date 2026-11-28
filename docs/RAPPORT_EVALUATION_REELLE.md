# Rapport d'évaluation scientifique — CyberGuard (Phase 5)

**Date :** 28 novembre 2026  
**Backend :** TensorFlow 2.21.0 (CPU), Keras 3.15.1, Scikit-learn 1.9.1, SciPy 1.18.1

---

## 1. Disponibilité des datasets réels (`CICIDS2017` et `UNSW-NB15`)

L'inspection du répertoire `data/raw/` montre qu'**aucun fichier CSV réel de CICIDS2017 ni d'UNSW-NB15 n'est actuellement présent** dans le projet (seul `.gitkeep` existe dans `data/raw/` et `data/processed/`).

> **Engagement d'intégrité scientifique :** Conformément aux consignes, aucun résultat sur données réelles n'a été inventé. Aucune performance supérieure à 90 % n'est revendiquée sur des données réelles en l'absence d'exécution sur les CSV authentiques.

### Fichiers attendus pour exécuter l'évaluation réelle

1. **CICIDS2017** (placer dans `data/raw/cicids2017/`) :
   - Les 8 fichiers `MachineLearningCVE/*.csv` (ex. `Monday-WorkingHours.pcap_ISCX.csv`, `Tuesday-WorkingHours.pcap_ISCX.csv`, ..., `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`).
   - Commande d'entraînement et d'évaluation indépendante :
     ```powershell
     .\.venv\Scripts\python.exe -m cyberguard.pipeline --dataset cicids --data_path data/raw/cicids2017 --epochs 60 --seed 42
     ```
2. **UNSW-NB15** (placer dans `data/raw/unsw_nb15/`) :
   - `UNSW_NB15_training-set.csv` et `UNSW_NB15_testing-set.csv` (avec colonne `attack_cat`).
   - Commande d'entraînement et d'évaluation indépendante :
     ```powershell
     .\.venv\Scripts\python.exe -m cyberguard.pipeline --dataset unsw --data_path data/raw/unsw_nb15 --epochs 60 --seed 42
     ```

Le pipeline applique automatiquement le découpage par blocs de session (`split_by_blocks`, 70/10/20), la normalisation `MinMaxScaler` apprise sur le train uniquement, la sélection de caractéristiques par consensus, le fenêtrage intra-bloc (`W=10`), le rééquilibrage SMOTE en espace fenêtres, la calibration des règles sur fenêtres pures et l'export des matrices/tableaux dans `models/<dataset>/`.

---

## 2. Résultats disponibles sur jeux synthétiques isolés (validation technique uniquement)

En attendant le dépôt des CSV réels dans `data/raw/`, les mesures ci-dessous proviennent exclusivement des jeux synthétiques générés par `generate_synthetic_dataset(..., n_total=20000, seed=42)` (**non représentatifs de la difficulté du trafic réel**).

### A. Comparaison des approches — CICIDS synthétique (4 567 fenêtres de test)

| Approche | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | FAR (%) | FNR (%) | AUC macro |
|---|---|---|---|---|---|---|---|
| **CNN-LSTM seul** | 97,83 | 98,07 | 97,83 | 97,81 | 0,06 | 0,00 | 0,9981 |
| **Règles expertes seules** | 84,94 | 89,11 | 84,94 | 85,06 | 0,11 | 24,54 | 0,9800 |
| **Fusion fixe (`alpha=0.5`)** | 98,60 | 98,69 | 98,60 | 98,60 | 0,00 | 0,00 | 0,9986 |
| **Hybride (CNN-LSTM + Règles)** | 97,83 | 98,06 | 97,83 | 97,80 | 0,06 | 0,14 | 0,9983 |

**Matrice de confusion binaire (Attaque vs Bénin — Hybride CICIDS synthétique, 4 567 fenêtres) :**
- Vrais Positifs (`VP`) = `2 792` | Vrais Négatifs (`VN`) = `1 770` | Faux Positifs (`FP`) = `1` | Faux Négatifs (`FN`) = `4`
- Temps d'analyse mesuré après warmup : `0,0312 ms/fenêtre` (CNN-LSTM) + `0,0011 ms/fenêtre` (Règles).

**Performances par classe (Hybride CICIDS synthétique) :**
- `Bot`, `DDoS`, `DoS Hulk`, `PortScan` : F1 = `100,00 %`
- `BENIGN` : F1 = `99,86 %` (`Support = 1 771`) | `DoS GoldenEye` : F1 = `99,81 %` (`Support = 264`)
- `FTP-Patator` : Precision = `78,89 %`, Rappel = `95,53 %`, F1 = `86,42 %` (`Support = 313`)
- `SSH-Patator` : Precision = `94,64 %`, Rappel = `74,62 %`, F1 = `83,45 %` (`Support = 331`)

### B. Comparaison des approches — UNSW-NB15 synthétique (4 238 fenêtres de test)

| Approche | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | FAR (%) | FNR (%) | AUC macro |
|---|---|---|---|---|---|---|---|
| **CNN-LSTM seul** | 96,67 | 95,72 | 96,67 | 96,11 | 0,00 | 0,00 | 0,9904 |
| **Règles expertes seules** | 61,82 | 47,74 | 61,82 | 51,22 | 0,00 | 65,54 | 0,8724 |
| **Fusion fixe (`alpha=0.5`)** | 96,65 | 95,79 | 96,65 | 96,09 | 0,00 | 0,00 | 0,9897 |
| **Hybride (CNN-LSTM + Règles)** | 96,30 | 95,16 | 96,30 | 95,63 | 0,00 | 1,04 | 0,9901 |

**Matrice de confusion binaire (Hybride UNSW synthétique, 4 238 fenêtres) :**
- Vrais Positifs (`VP`) = `2 381` | Vrais Négatifs (`VN`) = `1 832` | Faux Positifs (`FP`) = `0` | Faux Négatifs (`FN`) = `25`
- Temps d'analyse mesuré après warmup : `0,0338 ms/fenêtre` (CNN-LSTM) + `0,0014 ms/fenêtre` (Règles).

**Classes les moins performantes :**
- Sur CICIDS synthétique : confusion partielle entre `FTP-Patator` et `SSH-Patator` (profils statistiques très proches hormis le port 21/22).
- Sur UNSW synthétique : `Worms` obtient `0,00 %` (`Support = 71`), et `Reconnaissance` (`F1 = 86,59 %`) / `Fuzzers` (`F1 = 87,42 %`) / `Analysis` (`F1 = 89,47 %`) présentent des confusions inter-classes. De plus, 6 classes UNSW sur 10 ne possèdent pas de règle experte dédiée dans `RULE_SPEC` (d'où le `FNR = 65,54 %` pour les règles seules).
