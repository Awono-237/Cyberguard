# Rapport d'audit final et de fiabilisation — CyberGuard (Phase 5)

**Date :** 28 novembre 2026  
**Périmètre :** Audit complet des compteurs du laboratoire Docker, interface Streamlit, faux positifs réseau/web, notifications SMTP/SMS et sécurité applicative.

---

## 1. Audit des compteurs du laboratoire Docker (`RAPPORT_TESTS_PHASE4.md`)

Reconstitution exacte et arithmétiquement vérifiée des compteurs issus de l'exécution réelle `docker_isolated` :

| Grandeur | Valeur | Origine exacte |
|---|---|---|
| **Événements bruts collectés** | **1 036** | `18` flux Zeek (`sim_zeek_conn.log`) + `1 004` lignes brutes (`sim_network_flows.csv`) + `14` requêtes HTTP (`sim_http_access.jsonl`). *Précision :* dans les `1 004` lignes brutes du CSV synthétique, `clean_flows()` supprime `300` doublons et `25` lignes `NaN/inf`, laissant **`679` flux réseau valides** (`580` fenêtres temporelles de taille `W=10`). |
| **Détections transmises à `AlertManager`** | **487** | `4` détections comportementales Zeek + `23` détections comportementales sur `sim_network_flows.csv` + `453` fenêtres classées attaque par `CNN-LSTM + Règles` + `7` détections web (`WebMonitor`). Total = `4 + 23 + 453 + 7 = 487`. |
| **Événements non suspects** | **129** | `126` fenêtres `BENIGN` (sur les `580` fenêtres CICIDS après nettoyage : `580 - 453 - 1 = 126` fenêtres bénignes + `1` faux négatif sur attaque) + `2` requêtes HTTP bénignes (`GET /` et `GET /products?id=1`) sur les `14` requêtes HTTP (`14 - 12` requêtes malveillantes/suspectes). *Note :* les `18` flux Zeek ont tous participé aux 4 alertes agrégées (`7` PortScan, `6` SSH Brute Force, `1` DoS, `3` lents, + `1` flux). |
| **Alertes distinctes enregistrées (SQLite)** | **171** | `487` détections reçues moins `316` doublons regroupés par empreinte (`171 + 316 = 487`, cohérence exacte). |
| **Doublons identifiés (`SKIPPED_DEDUP`)** | **316** | `316` répétitions d'incidents identiques dans la fenêtre de déduplication (`300 s`), incrémentant `occurrence_count` sans créer de nouvelle alerte ni renvoyer de notification. |
| **Notifications envoyées / échouées** | **0 / 0** | Le test Docker s'est exécuté avec `notify=False` (aucun envoi SMTP/SMS réel). Les `316` lignes dans `notification_history` ont toutes le statut `SKIPPED_DEDUP`. |

---

## 2. Audit de l'interface Streamlit (`app.py` & `cyberguard/dashboard/`)

Vérification des 7 pages via `streamlit.testing.v1.AppTest` et serveur Uvicorn/Streamlit en direct (`http://127.0.0.1:8501`, `HTTP 200`) :
- **Source réelle des données :** Les pages `Tableau de bord`, `Gestion des alertes` et `Référentiel MITRE ATT&CK` lisent directement SQLite (`alerts`, `notification_history`, `analysis_runs`). Aucune donnée fictive n'est injectée en dur dans l'UI.
- **Navigation, filtres & boutons :** Testés sur les 7 pages (`test_streamlit_app_boots_and_navigates_all_pages_without_crash`) ; le changement de statut dans `Gestion des alertes` met à jour SQLite (`update_alert_status`), et `Paramètres` persiste `dedup_window_seconds` de manière bornée (`0–86400 s`).
- **Résilience aux fichiers invalides :** Ajout de `validate_uploaded_bytes()` dans [resources.py](file:///c:/Users/Hp/Desktop/CyberGuard/cyberguard/dashboard/resources.py) (rejet propre des fichiers vides, binaires contenant `\x00`, ou `> 50 Mo`) et gestion d'erreurs non bloquante si un modèle est absent (`test_config_error_resilience_missing_model`).
- **Protection des secrets :** Test automatisé vérifiant que `SMTP_PASSWORD` et `SMS_API_KEY` n'apparaissent jamais dans le rendu Streamlit (`mask_recipient` utilisé partout).

---

## 3. Analyse des faux positifs et corrections mesurées (Avant / Après)

### A. Surveillance réseau (`cyberguard/network/monitor.py`)
Sur les `679` flux propres (`sim_network_flows.csv`), l'audit a identifié **5 faux positifs** produits par `_behavioral_detections` sur des sessions `BENIGN` (`sess_0` et `sess_3`) :
1. **`DDoS` sur volume seul (`dos_flow_burst >= 25`) :** `sess_0` (`191` flux, `153 pps`) et `sess_3` (`26` flux, `80 pps`) étaient classés `DDoS` sans débit élevé.
2. **`PortScan` sans vérification de sonde :** la dispersion gaussienne autour du port `443` (`syn_ratio ~ 0,10`) déclenchait `PortScan`.
3. **`Brute Force` sur port `445` sans état d'échec :** du trafic bénin arrondi à `445` sans `conn_state` déclenchait `Brute Force`.

**Corrections appliquées dans [monitor.py](file:///c:/Users/Hp/Desktop/CyberGuard/cyberguard/network/monitor.py) :**
- `DDoS` sur rafale exige désormais aussi `max_pps >= 200` ou `max_bps >= 200 000`.
- `PortScan` exige `syn_ratio >= 0,30` (si `SYN Flag Count` présent) ou `failed_ratio >= 0,30` (si `conn_state` présent), ou `>= 15` ports distincts sinon.
- `Brute Force` exige `failed_ratio >= 0,25` (ou `>= 10` essais) lorsque `conn_state` est présent, et exclut le port `445` sans `conn_state` ainsi que les paquets moyens `> 400` octets.
- **Impact mesuré (avant → après) :** Faux positifs comportementaux sur sessions `BENIGN` réduits de **`5` → `0`**, tout en conservant **100 %** de détection sur les attaques Zeek simulées (`PortScan`, `SSH-Patator`, `DoS`, `Anomalie réseau`).

### B. Surveillance web (`cyberguard/web/features.py` & `detector.py`)
L'audit sur cas bénins réalistes et payloads évasifs a révélé **3 faux positifs** et **1 faux négatif (évasion)** :
1. **Évasion manquée :** `q=1/**/UNION/**/SELECT/**/1,2` échappait à `union_select` à cause des commentaires SQL `/**/`.
2. **Faux positifs :** `section=or 1=1 explanation` déclenchait `tautology_num` ; `6` `POST /login` légitimes (`200 OK`) déclenchaient `Brute Force HTTP` ; une URL OAuth de `535` caractères déclenchait `WEB_HTTP_ANOMALY` (`long_url_threshold=500`).

**Corrections appliquées dans [features.py](file:///c:/Users/Hp/Desktop/CyberGuard/cyberguard/web/features.py) et [detector.py](file:///c:/Users/Hp/Desktop/CyberGuard/cyberguard/web/detector.py) :**
- Tolérance aux commentaires inline `/**/` dans `union_select`.
- Durcissement de `tautology_num` (exige contexte SQL `'`, `"`, `--`, `#`, `;`, fin de paramètre).
- Comptage Brute Force HTTP limité aux échecs/blocages d'authentification (`status_code in (401, 403, 429)`).
- Relèvement de `long_url_threshold` à `1500` caractères.
- **Impact mesuré (avant → après) :** Faux positifs web sur jeu bénin de test **`3` → `0`** ; détection des attaques évasives **`2/3` → `3/3`**.

---

## 4. Vérification des notifications (SMTP & API SMS)

- **Envoi réel externe (Brevo) :**
  - **E-mail SMTP Brevo** (`smtp-relay.brevo.com:587`, STARTTLS) : vérifié en conditions réelles → statut **`SENT`** vers `aw***@gmail.com`.
  - **API SMS Brevo v3** (`https://api.brevo.com/v3/transactionalSMS/send`, `SMS_PROVIDER=brevo`) : vérifié en conditions réelles → statut **`SENT`** (`HTTP 201`) vers `***3066`.
- **Envoi réel local :** Testé également via serveur SMTP local et passerelle HTTP locale sur `127.0.0.1` ([test_phase3_modules.py](file:///c:/Users/Hp/Desktop/CyberGuard/tests/test_phase3_modules.py)).
- **Gestion d'erreurs :** Testé sur port fermé `127.0.0.1:1` ([test_phase5_reliability.py](file:///c:/Users/Hp/Desktop/CyberGuard/tests/test_phase5_reliability.py)) et vérifié lors du blocage IP initial côté Brevo (`HTTP 401` / `SMTP 525` / `SMTP 501`) → statuts `FAILED` enregistrés proprement en SQLite sans blocage de l'application.
- **Déduplication & Secrets :** `SKIPPED_DEDUP` vérifié ; les identifiants Brevo sont stockés uniquement dans `.env` (exclu de Git via `.gitignore`) et absents du code source ainsi que de `.env.example`.

---

## 5. Audit de sécurité applicative et du laboratoire

- **Isolation Docker :** [docker-compose.yml](file:///c:/Users/Hp/Desktop/CyberGuard/lab/docker-compose.yml) utilise un réseau `bridge` avec `internal: true` (aucun accès Internet), aucun `network_mode: host`, aucun `privileged: true`, `cap_drop: [ALL]`, `no-new-privileges: true`, `USER cyberlab` non-root, limites `mem_limit: 256m` / `cpus: 0.50`, et aucun port publié sur l'hôte.
- **Configuration Streamlit sécurisée :** Création de [config.toml](file:///c:/Users/Hp/Desktop/CyberGuard/.streamlit/config.toml) (`maxUploadSize = 50`, `enableCORS = false`, `enableXsrfProtection = true`, `gatherUsageStats = false`). Aucun `unsafe_allow_html=True`, `shell=True`, `eval(` ni `exec(` détecté sur les 47 fichiers Python scannés.
- **Suppression de `pickle.load` pour le scaler :** [DatasetArtifacts](file:///c:/Users/Hp/Desktop/CyberGuard/cyberguard/datasets/preprocessing.py) sérialise désormais le `MinMaxScaler` en JSON sûr (`scaler.json`, régénéré dans `models/cicids/` et `models/unsw/`), éliminant la désérialisation `pickle` dans le chemin d'inférence normal. *(Seul le fallback sklearn optionnel conserve `pickle.load` lorsque TensorFlow est absent.)*
- **`.gitignore` :** Exclut `.venv/`, `.env`, `data/raw/*`, `data/*.db`, `models/*`, `lab/output/*`. *(Note : le dossier n'est pas encore initialisé en dépôt Git `.git`.)*

---

## 6. Validation finale (`pytest`) et limitations restantes

- **Suite complète `pytest -v tests/` :** **20 tests exécutés et réussis** (`test_phase2_core.py`, `test_phase3_modules.py`, `test_phase4_app_and_lab.py`, `test_phase5_reliability.py`).
- **Limitations restantes à présenter au jury :**
  1. **Absence de CSV réels CICIDS2017 / UNSW-NB15 dans `data/raw/` :** Les performances actuelles portent uniquement sur données synthétiques ; une campagne d'entraînement/test sur les CSV réels reste requise avant toute revendication de performance opérationnelle.
  2. **Captures d'écran navigateur automatisées bloquées :** Chrome DevTools (`DevToolsActivePort`) n'étant pas activé sur le poste, les captures PNG n'ont pas été produites automatiquement (l'interface reste testable en direct via `streamlit run app.py`).
  3. **Collecteur Zeek natif absent sous Windows :** Le laboratoire Docker utilise des journaux Zeek représentatifs générés par les scénarios plutôt qu'une capture temps réel sur interface réseau hôte.
  4. **IP dynamique éventuelle côté Brevo :** En cas de changement d'adresse IP publique lors d'une démonstration, la nouvelle IP doit être autorisée dans Brevo (*Sécurité → IP autorisées*).
