# Rapport des tests et validation - Phase 4 (Streamlit & Laboratoire Docker isolé)

**Date :** 28 novembre 2026  
**Environnement :** `.venv` (Python 3.12.4, Streamlit 1.67.0, TensorFlow 2.21.0, Keras 3.15.1, Scikit-learn 1.9.1, Pandas 3.1.1, NumPy 2.5.5, Docker 29.9.3, Docker Compose v5.7.1)

---

## 1. Résultats des tests automatisés (`pytest`)

Commande exécutée : `.\.venv\Scripts\python.exe -m pytest -v tests/`  
Résultat : **15 tests collectés et exécutés** (Phases 2, 3 et 4 cumulées, incluant l'exécution réelle des conteneurs Docker).

### Détail des tests Phase 4 (`tests/test_phase4_app_and_lab.py`)

| Test | Exigence vérifiée | Résultat |
|---|---|---|
| `test_streamlit_app_boots_and_navigates_all_pages_without_crash` | Démarrage de `app.py`, navigation sans erreur sur les 7 pages et vérification qu'aucun secret (`SMTP_PASSWORD`, `SMS_API_KEY`) n'apparaît dans l'interface | **PASSED** |
| `test_config_error_resilience_missing_model` | Résilience si un modèle configuré est absent (`models/modele_inexistant`) : message d'erreur propre sans blocage | **PASSED** |
| `test_isolated_lab_simulation_feeds_sqlite_and_cleans_up` | Isolation `internal: true` de `lab/docker-compose.yml`, simulations locales `127.0.0.1`, alertes + statuts SQLite (`NOT_CONFIGURED`, `SKIPPED_DEDUP`), affichage Streamlit et nettoyage | **PASSED** |
| `test_docker_isolated_lab_end_to_end` | Build et exécution réelle des conteneurs `lab_web_target`, `lab_net_target` et `lab_simulator` sur le réseau interne isolé `cyberguard_lab_net`, transmission des détections réseau (Zeek simulé + `CNN-LSTM`) et web vers SQLite (`origin="simulation"`), puis arrêt et suppression complète (`docker compose down -v`) | **PASSED** |

---

## 2. Mesures observées lors de l'exécution réelle du laboratoire Docker

- **Détection Docker :** `Docker Compose version v5.7.1 | Server 29.9.3` (résolution automatique de `docker.exe` et `docker-credential-desktop` dans `lab/manage_lab.py`).
- **Mode exécuté :** `docker_isolated` (`cyberguard_lab_net`, `internal: true`, conteneurs non-root `cyberlab`).
- **Événements générés et analysés :**
  - Réseau (journal Zeek simulé) : `18` flux → `4` détections comportementales (`PortScan`, `SSH-Patator`, `DoS`, `Anomalie réseau`).
  - Réseau (`CNN-LSTM + Règles expertes`) : `1 004` flux → `476` détections transmises.
  - Web (`WebMonitor`, indépendant du CNN-LSTM) : `14` requêtes HTTP réelles vers `lab_web_target` → `7` détections (`SQL Injection`, `XSS`, `Directory Traversal`, `Brute Force HTTP`, `Comportement HTTP suspect`).
  - Base SQLite : `171` alertes distinctes enregistrées après déduplication (`1 036` événements analysés, `316` notifications ignorées par déduplication `SKIPPED_DEDUP`).
- **Nettoyage vérifié :** `docker compose -f lab/docker-compose.yml ps -a` ne laisse aucun conteneur actif ni résiduel, et `cleanup_lab_outputs()` supprime les 3 fichiers temporaires de `lab/output/`.

---

## 3. Limites restantes constatées sur le poste

1. **Captures d'écran navigateur automatisées :** La connexion à Google Chrome via Chrome DevTools a échoué (`ENOENT` sur `DevToolsActivePort` - débogage distant Chrome non activé sur le poste). Le serveur Streamlit a été vérifié en HTTP direct (`HTTP status: 200` sur `127.0.0.1:8501`) et via `AppTest`, mais aucune capture PNG automatique n'a été générée.
2. **Collecteur Zeek natif absent :** La génération réseau du laboratoire Docker produit un journal Zeek `conn.log` représentatif des connexions TCP simulées (sans capture temps réel sur interface hôte).
