# Documentation technique Phase 3 — Surveillance Réseau/Web, MITRE ATT&CK & Alertes

Ce document décrit les modules développés lors de la Phase 3, leurs interfaces prêtes pour la future interface **Streamlit**, ainsi que les instructions d'installation, de configuration sécurisée et d'exécution des tests.

---

## 1. Architecture et séparation des responsabilités

- **`cyberguard/network/`** : collecte de flux réseau (DataFrame, CSV, dictionnaires et journaux **Zeek `conn.log`** TSV/JSON), détection comportementale (`PortScan`, `Brute Force`, `DoS/DDoS`, anomalies lentes) et transmission au moteur hybride `CNN-LSTM` + `ExpertRuleEngine` (`models/cicids/` ou `models/unsw/`).
- **`cyberguard/web/`** : module **totalement indépendant** du `CNN-LSTM` réseau. Analyse les journaux/requêtes HTTP (Apache/Nginx, JSONL, CSV, DataFrame), normalise les charges utiles par double décodage URL et décodage HTML, extrait des caractéristiques dédiées au web, puis détecte `SQL Injection`, `XSS`, `Directory Traversal`, `Brute Force HTTP` et `Comportement HTTP suspect` (scanners, rafales `404`, méthodes atypiques).
- **`cyberguard/mitre/`** : catalogue MITRE ATT&CK (`T1046`, `T1110`, `T1110.001`, `T1498`, `T1499`, `T1071`, `T1190`, `T1059.007`, `T1083`, `T1595.002`) avec règle stricte de **justification technique** (`mapped=False` si les preuves sont insuffisantes).
- **`cyberguard/alerts/`** : enregistrement SQLite local (`alerts` et `notification_history`), classification par gravité (`INFO`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), déduplication par empreinte temporelle (`dedup_window_seconds`), traçabilité de l'origine (`surveillance_reseau`, `surveillance_web`, `dataset`, `simulation`), envoi automatique via **SMTP** (`smtplib`) et **API SMS** (`requests`).
- **`config/`** : chargement exclusif des secrets SMTP / SMS depuis `.env` ou variables d'environnement (conforme **ISO 27001** — voir `.env.example`).

---

## 2. Interfaces disponibles (prêtes pour Streamlit)

### Surveillance réseau (`cyberguard/network/`)
- `parse_zeek_conn_log(source)` → `pd.DataFrame`
- `zeek_to_canonical_flows(df_zeek)` → `pd.DataFrame`
- `collect_network_events(source, fmt="auto")` → `pd.DataFrame`
- `NetworkMonitor(bundle=..., alert_manager=...).analyze(source, origin="surveillance_reseau", fmt="auto", notify=True)`  
  Retourne `n_flows`, `cnn_lstm_executed`, `cnn_lstm_status`, `behavioral_detections`, `ai_detections`, `total_detections`, `alerts_dispatched`, `ai_raw`.

### Surveillance web (`cyberguard/web/`)
- `parse_http_events(source)` → `list[HttpEvent]`
- `normalize_http_payload(raw_text)` → `str`
- `extract_web_features(event)` → `dict`
- `WebMonitor(alert_manager=...).analyze(source, origin="surveillance_web", notify=True)`  
  Retourne `n_requests`, `features_df`, `detections`, `total_detections`, `alerts_dispatched`.

### Référentiel MITRE ATT&CK (`cyberguard/mitre/`)
- `map_detection_to_mitre(attack_type, origin, evidence)` → `MitreMapping`
- `summarize_mitre_mappings(mappings)` → `list[dict]`

### Gestion des alertes (`cyberguard/alerts/`)
- `AlertManager(storage=..., email_notifier=..., sms_notifier=..., dedup_window_seconds=300)`
  - `process_detection(...)`
  - `list_alerts(limit=200, origin=None, severity=None)`
  - `list_notifications(limit=200)`
  - `update_alert_status(alert_id, new_status)`
  - `get_stats()`

---

## 3. Instructions d'installation et de configuration

1. **Activer l'environnement virtuel et vérifier les dépendances :**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configurer les notifications (sans exposer de secrets dans Git) :**
   ```powershell
   Copy-Item .env.example .env
   # Éditer .env avec vos paramètres SMTP et passerelle API SMS de test
   ```
3. **Exécuter tous les tests contrôlés (Phases 2 et 3) :**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests/
   ```

---

## 4. Difficultés techniques identifiées

1. **Écart de schéma entre Zeek `conn.log` et CICIDS2017 :** Zeek fournit ~15 champs de connexion de base (`duration`, `orig_bytes`, `resp_bytes`, `history`, etc.), alors que le `CNN-LSTM` entraîné sur CICIDS2017 attend 32 variables statistiques calculées par CICFlowMeter. `NetworkMonitor` vérifie le taux de couverture du schéma avant d'invoquer `CNN-LSTM` : sur un `conn.log` brut, la détection s'appuie sur le détecteur comportemental réseau sans injecter de zéros artificiels dans le modèle profond ; sur des flux complets CICIDS/UNSW, la transmission au `CNN-LSTM` s'exécute automatiquement.
2. **Absence de Zeek/Docker natif sur le poste Windows :** Les tests de parsing Zeek et d'envoi SMTP/SMS utilisent des journaux Zeek réalistes et des serveurs locaux isolés (`127.0.0.1`) en attendant la phase Laboratoire Docker.
3. **Obfuscation des charges utiles HTTP :** Les attaques SQLi/XSS/Traversal encodées deux fois (`%2527`, `%252e%252e%252f`) nécessitent une double passe `unquote_plus` + `html.unescape` avant l'évaluation des motifs.
