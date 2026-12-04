# Rapport des tests et performances - Phase 2

**Date d'exécution :** 27-28 novembre 2026  
**Environnement :** `.venv` (Python 3.12.4, TensorFlow 2.21.0 CPU, Keras 3.15.1, Scikit-learn 1.9.1, SciPy 1.18.1, Pandas 3.1.1, NumPy 2.5.5, imbalanced-learn 0.14.2)  
**Périmètre des données :** Aucun CSV réel CICIDS2017 ou UNSW-NB15 n'étant présent dans `data/raw/`, les entraînements et tests ci-dessous ont été exécutés sur les **jeux synthétiques isolés** (`--demo`, `n_demo=20000`, `epochs=25`, `seed=42`, fenêtre `W=10`), suivis d'un test sur un jeu synthétique indépendant (`seed=999`).

---

## 1. Résultats des tests unitaires et d'intégration (`pytest`)

Commande exécutée : `.\.venv\Scripts\python.exe -m pytest -v tests/test_phase2_core.py`  
Résultat observé : **6 passed in 35.70s** (backend TensorFlow actif).

| Test | Ce qui a été vérifié | Statut |
|---|---|---|
| `test_deterministic_categorical_encoder_and_unseen_values` | Reproductibilité CRC32 + alignement strict des colonnes sur catégories inédites | PASSED |
| `test_zero_leakage_block_split_and_pure_alignment` | Aucun bloc partagé entre train/val/test et fenêtres strictement intra-blocs | PASSED |
| `test_rebalance_windows_preserves_shape` | Équilibrage SMOTE en espace fenêtres `(N, 10, F)` | PASSED |
| `test_r3_virtual_rule_does_not_favor_benign` | `R3` attribue une probabilité minimale à `BENIGN` et signale l'anomalie | PASSED |
| `test_decompose_far_no_double_counting` | Somme de décomposition du FAR cohérente sans double comptage | PASSED |
| `test_end_to_end_train_save_reload_and_analyze` | Entraînement complet, sauvegarde `.keras`/JSON/`pkl`, rechargement et analyse | PASSED |

---

## 2. Résultats du réentraînement et de l'évaluation (`CICIDS2017` synthétique)

- **Nettoyage :** 24 542 flux initiaux → 24 217 flux valides (25 `NaN/inf`, 300 doublons supprimés).
- **Découpage sans fuite (par blocs de session) :** train = 16 544 flux (14 780 fenêtres brutes → 160 000 après rééquilibrage), validation = 2 593 flux (2 341 fenêtres), test indépendant = 5 080 flux (4 567 fenêtres).
- **Caractéristiques sélectionnées :** 32 | **Règles calibrées :** `R1` à `R8` + `R0` (couverture test : 82,66 %).
- **Latence mesurée (après warmup) :** `0,0312 ms/fenêtre` (CNN-LSTM) et `0,0011 ms/fenêtre` (moteur de règles).

| Approche (test indépendant, 4 567 fenêtres) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | FAR (%) | FNR (%) | AUC macro |
|---|---|---|---|---|---|---|---|
| **CNN-LSTM seul** | 97,83 | 98,07 | 97,83 | 97,81 | 0,06 | 0,00 | 0,9981 |
| **Règles expertes seules** | 84,94 | 89,11 | 84,94 | 85,06 | 0,11 | 24,54 | 0,9800 |
| **Fusion fixe (`alpha=0.5`)** | 98,60 | 98,69 | 98,60 | 98,60 | 0,00 | 0,00 | 0,9986 |
| **Hybride (CNN-LSTM + Règles)** | 97,83 | 98,06 | 97,83 | 97,80 | 0,06 | 0,14 | 0,9983 |

### Test indépendant après rechargement (`load_pipeline` + `analyze_dataframe`, `seed=999`)
Sur 2 117 fenêtres générées indépendamment (`models/cicids/` rechargé depuis disque) :
- **Accuracy :** 98,063 % | **Precision :** 98,281 % | **Recall :** 98,063 % | **F1 :** 98,025 %
- **FAR :** 0,000 % (`FP=0`, `VN=810`) | **FNR :** 0,077 % (`FN=1`, `VP=1306`)

---

## 3. Résultats du réentraînement et de l'évaluation (`UNSW-NB15` synthétique)

- **Nettoyage :** 24 287 flux initiaux → 23 962 flux valides (25 `NaN/inf`, 300 doublons supprimés).
- **Découpage sans fuite :** train = 16 488 flux (14 729 fenêtres brutes → 80 000 après rééquilibrage), validation = 2 723 flux (2 471 fenêtres), test = 4 751 flux (4 238 fenêtres).
- **Caractéristiques sélectionnées :** 30 | **Règles calibrées :** `R3`, `R9`, `R10`, `R11` + `R0` (couverture test : 61,07 %).
- **Latence mesurée (après warmup) :** `0,0338 ms/fenêtre` (CNN-LSTM) et `0,0014 ms/fenêtre` (moteur de règles).

| Approche (test indépendant, 4 238 fenêtres) | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | FAR (%) | FNR (%) | AUC macro |
|---|---|---|---|---|---|---|---|
| **CNN-LSTM seul** | 96,67 | 95,72 | 96,67 | 96,11 | 0,00 | 0,00 | 0,9904 |
| **Règles expertes seules** | 61,82 | 47,74 | 61,82 | 51,22 | 0,00 | 65,54 | 0,8724 |
| **Fusion fixe (`alpha=0.5`)** | 96,65 | 95,79 | 96,65 | 96,09 | 0,00 | 0,00 | 0,9897 |
| **Hybride (CNN-LSTM + Règles)** | 96,30 | 95,16 | 96,30 | 95,63 | 0,00 | 1,04 | 0,9901 |

**Observations factuelles :**
1. Sur UNSW synthétique, 6 classes sur 10 n'ayant pas de règle dédiée (`Fuzzers`, `Generic`, `Analysis`, `Backdoors`, `Shellcode`, `Worms`), la branche *Règles expertes seules* obtient un FNR de 65,54 %, compensé par le modèle hybride (FNR ramené à 1,04 %, FAR à 0,00 %).
2. Sur l'hybride, la suppression des alertes non couvertes de confiance `< 0,60` élimine les faux positifs (`FAR=0,00 %` sur UNSW et `0,06 %` sur CICIDS) mais peut convertir quelques attaques peu confiantes en faux négatifs (`4 FN` sur CICIDS, `25 FN` sur UNSW, marqués `suspect_non_confirme`). Le seuil `susp_threshold` reste donc un paramètre ajustable sur données réelles.
3. La classe synthétique `Worms` (71 fenêtres en test, profil très proche de `Generic`/`Exploits` dans le générateur) n'a pas été reconnue (`F1=0,00 %`). Ce comportement devra être réévalué sur les CSV réels UNSW-NB15.

---

## 4. Artefacts sauvegardés et vérifiés

Dans `models/cicids/` et `models/unsw/` :
- `cnn_lstm.keras` (poids et architecture TensorFlow/Keras)
- `cnn_lstm_meta.json` (métadonnées et historique d'entraînement)
- `dataset_artifacts.json` (classes, encodeur catégoriel déterministe, caractéristiques retenues, variables clés)
- `scaler.pkl` (`MinMaxScaler`)
- `rules_calibrated.json` (règles `R0-R11` calibrées)
- `fusion_params.json` (vecteur $\beta$ appris et seuils d'arbitrage)
- `feature_selection.csv`, `evaluation_comparison.csv`, `evaluation_per_class.csv`, `evaluation_report.json`
