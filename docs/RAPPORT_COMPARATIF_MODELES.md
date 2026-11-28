# Rapport Comparatif des Modèles — CICIDS2017 vs UNSW-NB15 (Phase 6)

**Projet :** CyberGuard — IDS Hybride CNN-LSTM + Règles expertes  
**Date :** 28 novembre 2026  
**Statut global :** **Protocole et scripts prêts — Évaluation réelle en attente des CSV (`data/raw/`)**

---

## 1. Synthèse de disponibilité des jeux de données

L'exécution de [`scripts/run_phase6_evaluation.py`](../scripts/run_phase6_evaluation.py) (`--audit_only`) établit l'état suivant :

| Dataset | Dossier attendu | Fichiers détectés | Statut Phase 6 |
|---|---|---|---|
| **CICIDS2017** | `data/raw/cicids2017/` | `0` (seul `.gitkeep` dans `data/raw/`) | **Absent — Protocole prêt** |
| **UNSW-NB15** | `data/raw/unsw_nb15/` | `0` (seul `.gitkeep` dans `data/raw/`) | **Absent — Protocole prêt** |

En application stricte de la consigne (*« Si les datasets ne sont pas disponibles, signaler précisément leur absence et préparer uniquement le protocole d'évaluation »*), aucune métrique sur données réelles n'a été estimée ni extrapolée.

---

## 2. Comparaison architecturale et protocolaire (CNN-LSTM vs Règles vs Hybride)

Le système évalue trois branches sur les mêmes fenêtres de test indépendantes (`W = 10`, découpage par blocs sans fuite 70/10/20) :

1. **CNN-LSTM seul (`HybridDeepClassifier`)** :
   - Architecture : `Conv1D(64, k=3)` → `MaxPooling1D(2)` → `Dropout(0.3)` → `LSTM(128)` → `Dense(64)` → `Dropout(0.3)` → `Softmax(C)`.
   - Apprend sur les `n_features` sélectionnées par consensus (`32` sur CICIDS2017, `30` sur UNSW-NB15), normalisées `MinMax` sur Train et rééquilibrées par SMOTE sur Train fenêtré uniquement.
2. **Règles expertes seules (`ExpertRuleEngine`)** :
   - Intervalles statistiques calibrés sur fenêtres pures du Train (`R1`–`R8` sur CICIDS2017 ; `R3`, `R9`, `R10`, `R11` sur UNSW-NB15) + règle de normalité `R0` (quantiles 10–90 % du trafic normal).
   - Avantage : explicabilité immédiate et faible latence (`~0,001 ms/fenêtre`).
   - Limite connue : ne couvre pas toutes les familles d'attaques (notamment sur UNSW-NB15 faute de ports/drapeaux TCP dans `UNSW_ALIAS`), d'où un `FNR` élevé lorsque utilisée seule.
3. **Système Hybride (`AdaptiveFusion`)** :
   - Combine $S = \alpha \cdot P_{DL} + (1 - \alpha) \cdot P_{rules}$ où $\alpha = \sigma(g \cdot \beta)$ est optimisé par L-BFGS-B **exclusivement sur Validation** en fonction de la confiance du CNN-LSTM ($g_1$), de la couverture des règles ($g_2$) et de l'accord entre branches ($g_3$).
   - Applique un arbitrage explicite (priorité si règle forte et doute DL, suppression vers bénin sous `susp_threshold = 0.60` uniquement si aucune règle ne couvre la fenêtre).

---

## 3. Matrice comparative attendue sur données réelles

Ce tableau sera complété automatiquement dans `reports/phase6/<dataset>/comparison_summary.csv` lors de l'exécution sur les CSV réels :

| Dataset | Approche | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | FAR (%) | FNR (%) | Train (s) | Inférence (ms/fen.) |
|---|---|---|---|---|---|---|---|---|---|
| **CICIDS2017 (réel)** | CNN-LSTM seul | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* |
| **CICIDS2017 (réel)** | Règles expertes | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* |
| **CICIDS2017 (réel)** | Hybride adaptatif | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* |
| **UNSW-NB15 (réel)** | CNN-LSTM seul | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* |
| **UNSW-NB15 (réel)** | Règles expertes | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* |
| **UNSW-NB15 (réel)** | Hybride adaptatif | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* | *À mesurer* |

---

## 4. Différences structurelles anticipées entre CICIDS2017 et UNSW-NB15

| Critère | CICIDS2017 | UNSW-NB15 | Impact attendu sur la détection |
|---|---|---|---|
| **Nombre de classes** | 8 classes | 10 classes | Granularité plus fine et classes rares plus nombreuses sur UNSW (`Worms`, `Shellcode`, `Analysis`, `Backdoors`) |
| **Variables catégorielles** | Purement numériques après suppression des colonnes fuyantes | Inclut `proto`, `service`, `state` encodées par `DeterministicCategoricalEncoder` | Sensibilité au vocabulaire de services/protocoles entre Train et Test sur UNSW |
| **Couverture des règles (`RULE_SPEC`)** | 7 classes d'attaque couvertes (`R1`, `R2`, `R4`–`R8`) + `R3` lent | 3 classes couvertes (`R9`, `R10`, `R11`) + `R3` lent (`UNSW_ALIAS` limité à 5 métriques) | Couverture symbolique nettement plus faible sur UNSW-NB15 ; l'hybride s'appuie majoritairement sur le CNN-LSTM |
| **Arbitrage & Faux Négatifs** | Règles complémentaires du CNN-LSTM pour réduire le FAR | Sur un jeu où `R0` ou la suppression à `0.60` intervient, risque de léger surcroît de `FN` si une attaque rare a une confiance DL modérée | Vérifier sur données réelles le compromis exact FAR vs FNR entre `CNN-LSTM seul` et `Hybride` |

---

## 5. Limites expérimentales et points de vigilance scientifiques

1. **Données synthétiques ≠ données réelles** : les benchmarks synthétiques (`models/cicids/`, `models/unsw/`) présentent une séparabilité statistique artificielle (ex. > 96 % d'Accuracy globale sur synthétique) tout en révélant déjà deux faiblesses : confusion `FTP-Patator`/`SSH-Patator` sur CICIDS synthétique, et `F1 = 0,00 %` sur `Worms` + couverture règles limitée sur UNSW synthétique. Sur trafic réel, la présence de bruit, de sessions entrelacées et de dérives temporelles réduira vraisemblablement ces scores.
2. **Pas d'objectif artificiel à 90 %** : lors de l'exécution réelle, aucun seuil ne sera ajusté sur le jeu de test pour gonfler artificiellement les métriques.
3. **Isolation stricte des ensembles** : toute mesure retenue devra conserver l'assertion `isdisjoint` entre blocs Train, Validation et Test.

---

## 6. Scripts reproductibles & procédure d'exécution complète

Le script unifié [`scripts/run_phase6_evaluation.py`](../scripts/run_phase6_evaluation.py) orchestre l'audit, la vérification anti-fuite, les chronométrages d'entraînement/inférence, la génération des matrices de confusion et les rapports CSV/JSON :

```powershell
# Vérification de présence et intégrité CSV (sans modification des originaux)
.\.venv\Scripts\python.exe scripts/run_phase6_evaluation.py --dataset all --audit_only

# Exécution complète CICIDS2017 + UNSW-NB15 dès que les CSV sont placés dans data/raw/
.\.venv\Scripts\python.exe scripts/run_phase6_evaluation.py --dataset all --epochs 60 --seed 42
```

Fichiers produits par exécution dans `reports/phase6/` :
- `environment_metadata.json`, `audit_cicids.json`, `audit_unsw.json`
- `<dataset>/comparison_summary.csv`, `<dataset>/phase6_report.json`
- `<dataset>/confusion_matrix_{cnn_lstm,rules,hybrid}.csv`
- `<dataset>/per_class_{cnn_lstm,rules,hybrid}.csv`

---

## Annexe — Synthèse des mesures de référence synthétiques (`--demo` Phase 5, hors données réelles)

| Jeu synthétique | Modèle | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | FAR (%) | FNR (%) | Inférence (ms/fen.) |
|---|---|---|---|---|---|---|---|---|
| CICIDS synthétique (`4 567` fen.) | CNN-LSTM seul | 97,83 | 98,07 | 97,83 | 97,81 | 0,06 | 0,00 | 0,0312 |
| CICIDS synthétique (`4 567` fen.) | Règles expertes | 84,94 | 89,11 | 84,94 | 85,06 | 0,11 | 24,54 | 0,0011 |
| CICIDS synthétique (`4 567` fen.) | Hybride | 97,83 | 98,06 | 97,83 | 97,80 | 0,06 | 0,14 | 0,0323 |
| UNSW synthétique (`4 238` fen.) | CNN-LSTM seul | 96,67 | 95,72 | 96,67 | 96,11 | 0,00 | 0,00 | 0,0338 |
| UNSW synthétique (`4 238` fen.) | Règles expertes | 61,82 | 47,74 | 61,82 | 51,22 | 0,00 | 65,54 | 0,0014 |
| UNSW synthétique (`4 238` fen.) | Hybride | 96,30 | 95,16 | 96,30 | 95,63 | 0,00 | 1,04 | 0,0352 |

*(Source exacte : [`models/cicids/evaluation_report.json`](../models/cicids/evaluation_report.json) et [`models/unsw/evaluation_report.json`](../models/unsw/evaluation_report.json), `synthetic_mode = true`.)*
