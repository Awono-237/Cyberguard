# Documentation des modules Phase 2 — Cœur Datasets, IA, Règles & Évaluation

Cette documentation décrit l'API Python modulaire extraite et corrigée depuis `ids_hybride_cnn_lstm.py`, prête à être appelée par la future interface Streamlit ou en exécution autonome.

---

## 1. `cyberguard.datasets`

### Chargement (`loader.py`)
- `load_cicids(path: str) -> pd.DataFrame`  
  Charge les CSV CICIDS2017, supprime les colonnes dupliquées (`.1`) et les colonnes fuyantes (`Flow ID`, `Destination IP`, `Dst IP`, `Timestamp`, `Source Port`, `Src Port`), renomme `Source IP`/`Src IP` en `src_id`, nettoie les libellés et filtre les 8 classes cibles (`CICIDS_CLASSES`).
- `load_unsw(path: str) -> pd.DataFrame`  
  Charge les fichiers UNSW-NB15 (`*training-set*.csv`, `*testing-set*.csv`), normalise `attack_cat` en `label`, renomme `srcip` en `src_id`, supprime les colonnes d'identification et filtre `UNSW_CLASSES`.
- `generate_synthetic_dataset(dataset="cicids", n_total=36000, seed=42) -> pd.DataFrame`  
  Génère un jeu de flux réseau synthétique structuré par sessions distinctes (`sess_0`, `sess_1`, ...) pour les tests hors-ligne.
- `load_dataset(dataset="cicids", data_path=None, n_demo=36000, seed=42) -> tuple[pd.DataFrame, bool]`  
  Point d'entrée unifié renvoyant `(df, is_synthetic)`.

### Prétraitement & Artefacts (`preprocessing.py`)
- `clean_flows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]`  
  Remplace `±inf` par `NaN`, supprime les lignes incomplètes et doublons.
- `DeterministicCategoricalEncoder`  
  Encodeur catégoriel reproductible (one-hot pour cardinalité `<= 15`, hachage déterministe `zlib.crc32 % 16` au-delà) conservant exactement l'ordre `feature_columns` à l'inférence.
- `assign_session_blocks(y, groups=None, block_size=50) -> np.ndarray`  
  Regroupe les flux contigus en identifiants de blocs de session.
- `split_by_blocks(y, block_ids, split=(0.70, 0.10, 0.20), seed=42) -> tuple[np.ndarray, np.ndarray, np.ndarray]`  
  Partitionne train/validation/test **au niveau des blocs** (aucune session partagée entre ensembles).
- `select_features(X_tr, y_tr, feature_names, n_keep, seed=42, fast_mode=False) -> tuple[list[int], pd.DataFrame]`  
  Consensus 2/3 entre Information Mutuelle, Random Forest (+ XGBoost si présent) et RFE.
- `make_windows(X, y, window, groups=None, return_indices=False)`  
  Construit des fenêtres glissantes de taille `window` sans franchir les frontières de groupes ; retourne optionnellement la matrice exacte d'indices `win_idx` pour calculer `pure_tr` sans décalage.
- `rebalance_windows(W_X, W_y, dataset="cicids", seed=42, fast_mode=False)`  
  Sous-échantillonnage de la classe majoritaire et SMOTE appliqués sur les **fenêtres temporelles déjà construites** (jamais sur des flux isolés concaténés).
- `DatasetArtifacts`  
  Conteneur sérialisable (`save(dir)` / `load(dir)`) regroupant encodeur catégoriel, `MinMaxScaler`, caractéristiques sélectionnées et variables clés.

---

## 2. `cyberguard.ai`

- `build_cnn_lstm(window, n_features, n_classes, dropout_rate=0.3)`  
  Architecture CNN 1D + MaxPooling + Dropout + LSTM(128) + Dense(64) + Softmax.
- `build_lstm`, `build_cnn1d`, `build_dnn`  
  Architectures de référence conservées pour comparaison.
- `HybridDeepClassifier`  
  - `fit(W_tr, y_tr, W_va, y_va)` : entraînement avec `EarlyStopping` et `ReduceLROnPlateau(patience = max(1, patience // 2))` sous TensorFlow/Keras, ou repli `MLPClassifier` avec sauvegarde/restauration exacte des meilleurs poids.
  - `warmup(sample_batch)` : chauffe du graphe avant mesure de latence.
  - `predict_proba(W_X, batch_size=1024)` : retourne les probabilités `(N, C)`.
  - `save(dir)` / `load(dir)` : sauvegarde `.keras` (ou `_sklearn.pkl`) + `cnn_lstm_meta.json`.

---

## 3. `cyberguard.rules`

- `ExpertRuleEngine`  
  - `calibrate(W_tr_key, y_win, pure_mask=None)` : calibre `R1–R11` et `R0` sur les fenêtres pures. Corrige `R3` (`DoS lent` virtuelle) afin que `P[benign] = (1 - w_v) / C` reste strictement inférieure aux probabilités des classes d'attaque.
  - `add_dynamic_rule(...)`, `remove_dynamic_rule(rule_id)`, `list_rules()` : gestion de règles dynamiques SOC sur les variables clés.
  - `infer(W_key)` : retourne `(Pr, cov, wgt, rid, just, virt)`.
  - `save(path)` / `load(path)` : sérialisation JSON complète (incluant bornes infinies, `R0` et règles dynamiques).
- `AdaptiveFusion`  
  - `fit(P_dl, P_rules, cov, y, virt=None)` : apprend $\beta$ par `L-BFGS-B` sur validation.
  - `decide(...)` : fusion $S = \alpha P_{DL} + (1-\alpha)P_{\text{règles}}$, priorité symbolique et suppression des fausses alertes (`conf < 0.60`), statut `suspect_non_confirme` pour `R3` non confirmée.
  - `save(path)` / `load(path)` : persistance JSON.

---

## 4. `cyberguard.evaluation`

- `compute_far_fnr(y_true, y_pred, benign_idx)`
- `compute_global_metrics(y_true, y_pred, benign_idx)` (`Accuracy`, `Precision`, `Recall`, `F1`, `FAR`, `FNR`, `VP`, `VN`, `FP`, `FN`)
- `compute_per_class_report(y_true, y_pred, class_names)`
- `compute_confusion_matrix(y_true, y_pred, n_classes)`
- `compute_roc_macro(y_true, P, n_classes)`
- `compare_approaches(...)` : compare **CNN-LSTM seul**, **Règles expertes seules**, **Fusion fixe (`alpha=0.5`)** et **Hybride (CNN-LSTM + Règles)**.
- `decompose_far_reduction(...)` : décomposition corrigée sans double comptage entre `R0`, suppression et $\alpha$ adaptatif.

---

## 5. `cyberguard.pipeline` (Interface haut niveau pour Streamlit)

- `train_and_evaluate(dataset="cicids", data_path=None, demo=True, n_demo=36000, epochs=60, seed=42, models_dir="models", fast_mode=False) -> dict`  
  Exécute tout le pipeline corrigé, sauvegarde les artefacts dans `models/<dataset>/` et retourne métriques, comparatifs et `PipelineBundle`.
- `load_pipeline(directory: str) -> PipelineBundle`  
  Recharge en une seule commande tous les artefacts sauvegardés (`artifacts`, `model`, `rule_engine`, `fusion`).
- `analyze_dataframe(df_raw: pd.DataFrame, bundle: PipelineBundle) -> dict`  
  Analyse un DataFrame importé (ex. CSV chargé dans Streamlit), retourne le tableau détaillé des prédictions, scores, statuts, règles déclenchées et justifications.
