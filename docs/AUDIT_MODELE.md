# Rapport d'audit technique — Modèle hybride existant (`ids_hybride_cnn_lstm.py`)

**Fichier audité :** `ids_hybride_cnn_lstm.py` (1 363 lignes)  
**Statut :** Conservé intact (aucune suppression ni réécriture effectuée lors de cette phase).

---

## 1. Synthèse fonctionnelle et architecture du script

Le fichier `ids_hybride_cnn_lstm.py` implémente un pipeline expérimental autonome en ligne de commande (`argparse`) reproduisant le protocole d'évaluation d'un mémoire universitaire pour un IDS hybride neuro-symbolique.

### Chaîne de traitement (`run_once`)
1. **Chargement des données** :
   - Mode réel : `load_cicids()` (CICIDS2017) ou `load_unsw()` (UNSW-NB15).
   - Mode démonstration (`--demo`) : `make_synthetic()` générant un jeu synthétique par sessions pour `cicids` ou `unsw`.
2. **Nettoyage & Encodage** :
   - `clean()` remplace `±inf` par `NaN`, supprime les lignes incomplètes et les doublons.
   - `encode_categoricals()` applique un one-hot encoding si cardinalité `<= 15`, sinon un hachage sur 16 dimensions.
3. **Partitionnement & Normalisation** :
   - `train_test_split` stratifié `70 % / 10 % / 20 %` (`train / val / test`), puis tri des indices.
   - `MinMaxScaler` ajusté uniquement sur `train` (`i_tr`).
4. **Sélection de caractéristiques (`select_features`)** :
   - Échantillonnage jusqu'à 20 000 flux du `train`.
   - Vote par consensus (`>= 2/3`) entre : Information Mutuelle (`mutual_info_classif`), importance combinée (`RandomForest` + `XGBoost` si disponible), et `RFE` (Random Forest).
   - Retient `32` caractéristiques pour CICIDS2017 et `30` pour UNSW-NB15.
5. **Rééquilibrage (`rebalance`)** :
   - Sous-échantillonnage de la classe majoritaire (`750 000` pour `BENIGN` CICIDS, `900 000` pour `Normal` UNSW, ou `33 %` en mode `--demo`).
   - Sur-échantillonnage SMOTE (`imblearn.over_sampling.SMOTE`, ou `smote_simple` en secours) vers des planchers configurés (`20 000` CICIDS, `8 000` UNSW, `1 000` pour les classes très rares comme `Worms`).
6. **Fenêtrage temporel (`make_windows`)** :
   - Séquences glissantes de longueur `W = 10` flux consécutifs (regroupés par `src_id` si disponible).
7. **Branche Deep Learning & Références (`DeepModel`)** :
   - `CNN-LSTM` (modèle principal) : `Conv1D(64, k=3)` -> `MaxPooling1D(2)` -> `Dropout(0.3)` -> `LSTM(128)` -> `Dense(64, relu)` -> `Dropout(0.3)` -> `Softmax`.
   - Modèles de comparaison : `LSTM` (128 -> 64), `CNN 1D` (64/128/64 sur l'axe des caractéristiques), `DNN (3x128)` (+ BatchNorm), `Random Forest` (300 arbres, 100 en démo), `SVM (RBF)` (max 300 000 flux, 3 000 en démo).
   - Fallback automatique sur `sklearn.neural_network.MLPClassifier` si TensorFlow est absent (`HAS_TF = False`).
8. **Moteur de règles expertes (`ExpertRuleEngine`)** :
   - Calibration des seuils `[p5, p95]` (avec marge `eps` de 2 %) sur les fenêtres pures du `train` à partir des variables brutes non normalisées (`Wtr_key`).
   - Règle de normalité `R0` sur les percentiles `[0.1, 99.9]` des fenêtres bénignes (`poids = 0.95`).
9. **Fusion adaptative & Décision (`AdaptiveFusion`)** :
   - Poids adaptatif $\alpha = \sigma(g \cdot \beta)$ où $g = [1,\; 1 - H_{norm}(P_{DL}),\; \text{cov},\; \text{accord} \times \text{cov}]$.
   - $\beta$ optimisé par `scipy.optimize.minimize` (`L-BFGS-B`) sur l'ensemble de validation.
   - Score fusionné : $S = \alpha P_{DL} + (1 - \alpha) P_{\text{règles}}$.
   - **Arbitrage** : priorité symbolique si `cov == 1`, `wgt >= 0.85`, règle non virtuelle et écart de score `<= 0.15` ; suppression des alertes non couvertes (`cov == 0`) si confiance `< 0.60` (statut `suspect_non_confirme` reclassé bénin).
10. **Évaluation & Concordance (`concordance_memoire`)** :
    - Export des métriques (`Accuracy`, `Precision`, `Recall`, `F1`, `FAR`, `FNR`, `ROC/AUC`), étude d'ablation, décomposition du FAR, temps d'inférence et tableau comparatif avec `REF_MEMOIRE`.

---

## 2. Bibliothèques identifiées dans le script

| Bibliothèque | Rôle dans le script | Statut |
|---|---|---|
| `numpy`, `pandas` | Calcul matriciel, chargement et manipulation CSV | Obligatoire |
| `scipy` (`scipy.special.expit`, `scipy.optimize.minimize`) | Sigmoïde et optimisation `L-BFGS-B` de $\beta$ | Obligatoire |
| `scikit-learn` | Split, `MinMaxScaler`, sélection (`MI`, `RFE`), `RF`, `SVM`, `NearestNeighbors`, `MLPClassifier`, métriques | Obligatoire |
| `matplotlib`, `seaborn` | Génération des figures et matrices de confusion | Obligatoire |
| `tensorflow` / `keras` | Construction et entraînement `CNN-LSTM`, `LSTM`, `CNN 1D`, `DNN` | Optionnel (fallback `MLPClassifier`) |
| `imbalanced-learn` (`SMOTE`) | Sur-échantillonnage des classes minoritaires | Optionnel (fallback `smote_simple`) |
| `xgboost` | Importance de variables dans `select_features` (import dynamique ligne 385) | Optionnel |

---

## 3. Inventaire des règles expertes implémentées

Les spécifications sont définies dans `RULE_SPEC` (lignes 540–555) et `ExpertRuleEngine` (lignes 560–678) :

| ID | Classe cible | Poids | Variables clés utilisées | Particularité |
|---|---|---|---|---|
| **R0** | `BENIGN` / `Normal` | `0.95` | Toutes les variables clés du dataset | Déclenchée si aucune règle d'attaque ne tire et toutes les moyennes de fenêtre sont dans `[p0.1, p99.9]` |
| **R1** | `PortScan` | `0.90` | `Flow Duration`, `Total Fwd Packets`, `SYN Flag Count`, `Flow Packets/s` | Condition supplémentaire : `>= 6` ports destination distincts dans la fenêtre |
| **R2** | `DDoS` | `0.92` | `Flow Packets/s`, `Total Fwd Packets`, `Flow Bytes/s`, `Flow Duration` | Calibration `[p5, p95]` |
| **R3** | `DoS lent` *(virtuelle)* | `0.85` | `Flow Duration` (`>= p98` bénin), `Flow Bytes/s` (`<= p2` bénin), `FIN Flag Count` (`<= 0.5`) | Règle virtuelle (`cls = -1`) destinée aux attaques lentes hors périmètre multiclasse |
| **R4** | `FTP-Patator` | `0.88` | `Destination Port`, `Flow IAT Std`, `Packet Length Mean`, `Packet Length Std` | Calibration `[p5, p95]` |
| **R5** | `SSH-Patator` | `0.88` | `Destination Port`, `Flow IAT Std`, `Packet Length Mean`, `Packet Length Std` | Calibration `[p5, p95]` |
| **R6** | `Bot` | `0.82` | `Destination Port`, `Flow IAT Std`, `Flow Bytes/s`, `Packet Length Std` | Calibration `[p5, p95]` |
| **R7** | `DoS Hulk` | `0.87` | `Flow Bytes/s`, `ACK Flag Count`, `Fwd Packet Length Max`, `Flow IAT Mean` | Calibration `[p5, p95]` |
| **R8** | `DoS GoldenEye` | `0.85` | `FIN Flag Count`, `ACK Flag Count`, `Flow Duration`, `Flow IAT Mean` | Calibration `[p5, p95]` |
| **R9** | `Reconnaissance` | `0.80` | `Flow Duration`, `Total Fwd Packets`, `Flow Packets/s` | Généralisation UNSW-NB15 |
| **R10** | `DoS` | `0.80` | `Flow Packets/s`, `Flow Bytes/s`, `Total Fwd Packets` | Généralisation UNSW-NB15 |
| **R11** | `Exploits` | `0.80` | `Packet Length Mean`, `Flow Bytes/s`, `Flow Duration` | Généralisation UNSW-NB15 |

---

## 4. Compatibilité avec CICIDS2017 et UNSW-NB15

### CICIDS2017 (`load_cicids`)
- **Classes retenues (8/15)** : `BENIGN`, `DoS Hulk`, `PortScan`, `DDoS`, `DoS GoldenEye`, `FTP-Patator`, `SSH-Patator`, `Bot`. Les classes minoritaires (`Web Attack`, `Infiltration`, `Heartbleed`, `DoS slowloris`, `DoS Slowhttptest`) sont filtrées à la ligne 200.
- **Variante attendue** : `MachineLearningCVE` (78 colonnes numériques + `Label`, sans `Source IP`).
- **Point de vigilance sur variante `TrafficLabelling`** : si les CSV contiennent `Flow ID`, `Destination IP` ou `Timestamp`, `load_cicids` ne les supprime pas (contrairement à `load_unsw`), ce qui provoque un encodage par hachage de ces identifiants et introduit une fuite de données.
- **Absence d'IP source** : sur `MachineLearningCVE`, `groups_all` vaut `None`, donc les fenêtres de 10 flux agrègent des flux consécutifs du fichier indépendamment de la source.

### UNSW-NB15 (`load_unsw`)
- **Variante attendue** : fichiers `UNSW_NB15_training-set.csv` et `testing-set.csv` (qui contiennent `attack_cat`, `dur`, `rate`, `sload`, `spkts`, `smean`).
- **Incompatibilité avec les 4 CSV bruts (`UNSW-NB15_1..4.csv`)** : les fichiers bruts n'ont pas d'en-tête par défaut et utilisent d'autres noms/schémas (ex. absence de `rate`, `smeansz` au lieu de `smean`).
- **Couverture partielle des règles** : `UNSW_ALIAS` ne mappe que 5 colonnes. Seules `Normal` (`R0`), `Reconnaissance` (`R9`), `DoS` (`R10`), `Exploits` (`R11`) et `DoS lent` (`R3`) ont des règles ; les 6 autres classes (`Fuzzers`, `Generic`, `Analysis`, `Backdoors`, `Shellcode`, `Worms`) reposent uniquement sur la branche DL.

---

## 5. Erreurs, limitations et améliorations nécessaires

### Erreurs et biais critiques identifiés
1. **Fuite de données et rupture temporelle lors du split** (lignes 881–886) :
   `train_test_split` aléatoire découpe les flux individuellement avant `make_windows`. Des flux d'une même rafale se retrouvent dans `train`, `val` et `test`, et les fenêtres de test relient des flux non contigus à l'origine.
2. **Fenêtrage sur données SMOTE sans groupes** (lignes 903–913) :
   `rebalance()` empile les flux synthétiques classés par étiquette en fin de tableau, puis `make_windows(..., None)` génère des fenêtres de 10 flux synthétiques homogènes, ce qui ne reflète pas les séquences réelles en validation/test.
3. **Désalignement du masque `pure_tr`** (lignes 923 et 975–977) :
   `Wtr_key` est fenêtré avec `groups=g_tr` (qui écarte les transitions de source et séquences `< W`), mais `_ix` indexe linéairement `0..len(ytr_key)-1` dans `y_all[i_tr]`. Dès qu'une colonne `src_id` existe, `pure_tr` est décalé.
4. **Comportement inversé de la règle virtuelle `R3`** (lignes 661–665) :
   `R3` attribue `1 - 0.85 = 0.15` à `BENIGN` et `0.85 / (C - 1)` à chaque classe d'attaque (`0.121` pour `C=8`, `0.094` pour `C=10`). `BENIGN` devient donc la probabilité maximale de `Pr`, ce qui pousse `AdaptiveFusion` vers `BENIGN` au lieu de signaler une anomalie.
5. **Double comptage dans la décomposition du FAR** (lignes 1104–1110) :
   `far_nor0` est calculé avec `use_suppression=False`, mais comparé à `far_hyb` (suppression active) au lieu de `far_ns`, incluant deux fois l'effet de la suppression dans `part_r0`.

### Bugs techniques et limitations pour la mise en production
6. **Hachage catégoriel non déterministe** (ligne 313) : `hash(s) % 16` varie à chaque démarrage de l'interpréteur Python (`PYTHONHASHSEED`). À remplacer par `zlib.crc32` ou `hashlib.md5`.
7. **Callback `ReduceLROnPlateau` mort** (lignes 504–506) : `patience=10` est supérieur à `EarlyStopping(patience=5)` et ne se déclenche donc jamais.
8. **Benchmark d'inférence biaisé** (lignes 964–970) : mesure de débit par lots (`batch_size=1024`) divisée par `N`, avec compilation/tracing TensorFlow comptabilisée sur le premier modèle (`LSTM`).
9. **Couplage monolithique & absence de persistance** : le script ré-entraîne tout à chaque lancement sans sauvegarder les artefacts (`model.keras`, `scaler`, `chosen_features`, règles calibrées, vecteur `beta`). De plus, il mélange l'exercice pédagogique `tp_lstm_exercice4` (ligne 853) avec le pipeline IDS.
10. **Règles purement statiques sur percentiles** : les règles actuelles ne gèrent pas encore l'ajout/mise à jour dynamique (règles SOC, IP/ports suspects, signatures web HTTP).
11. **Fallback `MLPClassifier` incomplet** (lignes 514–527) : lorsque TensorFlow est absent, `best_w` est initialisé à `None` mais n'est jamais sauvegardé ni restauré à l'arrêt anticipé, et l'alternance `partial_fit` (`ep == 0`) / `fit` (`ep > 0`) dépend du comportement interne de `warm_start`.
12. **Remplacement identitaire sans effet** (ligne 199) : dans `load_cicids`, `replace({"DoS Hulk": "DoS Hulk", "DoS GoldenEye": "DoS GoldenEye"})` est un no-op résiduel.

---

## 6. Composants réutilisables et stratégie d'extraction

L'audit montre qu'une grande partie du cœur algorithmique de `ids_hybride_cnn_lstm.py` est directement réutilisable en l'extrayant proprement dans les modules `cyberguard/` :

| Composant dans `ids_hybride_cnn_lstm.py` | Réutilisabilité | Module cible | Adaptations nécessaires |
|---|---|---|---|
| `load_cicids`, `load_unsw`, `clean`, `encode_categoricals` | **Élevée** | `cyberguard/datasets` | Supprimer `Flow ID`/`Timestamp`/`Destination IP` sur CICIDS complet ; remplacer `hash(s)` par un hachage déterministe (`zlib.crc32`) ; persister les schémas de colonnes. |
| `select_features`, `rebalance`, `make_windows` | **Moyenne / à corriger** | `cyberguard/datasets` & `cyberguard/ai` | Corriger le split par sessions/blocs avant fenêtrage, éviter les fenêtres SMOTE artificielles, retourner les indices exacts pour `pure_tr`. |
| `build_cnn_lstm`, `DeepModel` | **Élevée** | `cyberguard/ai` | Séparer `fit` (offline) et `predict_proba` (online), ajouter `save`/`load` (`.keras` + `scaler.pkl`), corriger `ReduceLROnPlateau` (`patience < EarlyStopping`), prévoir un warmup au chargement. |
| `RULE_SPEC`, `UNSW_ALIAS`, `ExpertRuleEngine` | **Élevée** | `cyberguard/rules` | Conserver `R0–R11`, corriger la distribution de `R3` (ne pas donner la proba max à `BENIGN`), sérialiser/charger les seuils calibrés en JSON et étendre avec des règles dynamiques et web. |
| `norm_entropy_confidence`, `AdaptiveFusion` | **Élevée** | `cyberguard/rules` & `cyberguard/alerts` | Réutiliser directement la fusion $S = \alpha P_{DL} + (1-\alpha)P_{\text{règles}}$ et les statuts (`benin`, `alerte`, `suspect_non_confirme`), en sérialisant $\beta$ et en ajoutant la gravité + mapping MITRE ATT&CK. |
| `far_fnr`, `global_metrics`, `roc_macro`, `plot_*` | **Élevée** | `cyberguard/ai` & `cyberguard/dashboard` | Réutiliser les métriques et adapter les graphiques pour l'affichage interactif dans Streamlit (corrigé pour `part_r0`). |
| `tp_lstm_exercice4`, `REF_MEMOIRE`, `concordance_memoire` | **Hors périmètre plateforme** | Conservé dans le script d'origine | Spécifique au mémoire/TP ; ne pas embarquer dans l'application Streamlit. |

---

## 7. Améliorations recommandées pour la suite du projet

1. **Séparer l'entraînement (offline) de l'inférence (online)** et persister tous les artefacts (`model.keras`, `MinMaxScaler`, indices de features, `rules.json`, `beta`).
2. **Corriger la méthodologie d'entraînement** : split par sessions/blocs temporels, alignement exact de `pure_tr` dans `make_windows`, correction de `R3`, hachage déterministe, correction de `part_r0`.
3. **Industrialiser le moteur de règles** : conserver les règles calibrées `R0–R11` et permettre l'ajout de règles dynamiques (seuils, listes IP/ports, signatures web HTTP).
4. **Ne pas mélanger réseau et web** : le modèle CNN-LSTM actuel est entraîné sur des flux réseau tabulaires/séquentiels (CICIDS2017 / UNSW-NB15) ; la surveillance web (SQLi, XSS, Directory Traversal) utilisera son propre extracteur de caractéristiques HTTP et ses règles dédiées avant fusion/corrélation au niveau des alertes.
5. **Exposer une interface de prédiction unifiée** directement consommable par le tableau de bord **Streamlit** et associée au référentiel **MITRE ATT&CK**.
