# CyberGuard - Plateforme intelligente hybride de détection des cyberattaques

CyberGuard est une plateforme Python de détection des cyberattaques combinant un modèle Deep Learning **CNN-LSTM (TensorFlow/Keras)** et un **moteur de règles expertes** (statiques et dynamiques), pilotée par une interface **Streamlit** et accompagnée d'un laboratoire de simulation isolé.

## Technologies validées

- **Langage :** Python 3.12 (`3.12.4`)
- **Interface & Tableau de bord :** Streamlit (`1.67.0`)
- **IA & Data Science :** TensorFlow (`2.21.0`), Keras (`3.15.1`), Scikit-learn (`1.9.1`), SciPy (`1.18.1`), Pandas (`3.1.1`), NumPy (`2.5.5`), imbalanced-learn (`0.14.2`), Matplotlib, Seaborn
- **Notifications :** SMTP (`smtplib`) et API SMS HTTP (`requests`)
- **Stockage :** SQLite local (`sqlite3`)
- **Référentiels :** MITRE ATT&CK & bonnes pratiques ISO 27001
- **Simulation isolée :** Docker (`lab/docker-compose.yml`) ou cibles éphémères isolées `127.0.0.1`

## Structure du projet

- [`app.py`](app.py) : point d'entrée de l'interface web Streamlit (7 pages modulaires dans `cyberguard/dashboard/views/`)
- [`ids_hybride_cnn_lstm.py`](ids_hybride_cnn_lstm.py) : script expérimental initial (conservé intact, audité dans [`docs/AUDIT_MODELE.md`](docs/AUDIT_MODELE.md))
- `cyberguard/datasets/`, `cyberguard/ai/`, `cyberguard/rules/`, `cyberguard/evaluation/`, [`cyberguard/pipeline.py`](cyberguard/pipeline.py) : cœur hybride corrigé et persistance
- `cyberguard/network/`, `cyberguard/web/`, `cyberguard/mitre/`, `cyberguard/alerts/` : surveillance réseau/web séparée, mapping MITRE ATT&CK justifié, alertes SQLite et notifications SMTP/SMS
- `lab/` : laboratoire de simulation isolé (`Dockerfile`, `docker-compose.yml`, cibles et scénarios reproductibles)
- `docs/` : documentation d'audit, architecture, guides et rapports de tests

## Commandes exactes de démarrage

```powershell
# 1. Activer l'environnement virtuel
.\.venv\Scripts\Activate.ps1

# 2. (Optionnel) Configurer SMTP / API SMS sans exposer de secrets
Copy-Item .env.example .env

# 3. Lancer la suite de tests automatisés
.\.venv\Scripts\python.exe -m pytest -v tests/

# 4. Démarrer l'interface web Streamlit CyberGuard
.\.venv\Scripts\streamlit.exe run app.py
```

Documentation détaillée :
- Installation sous Windows : [`docs/GUIDE_INSTALLATION_WINDOWS.md`](docs/GUIDE_INSTALLATION_WINDOWS.md)
- Utilisation de l'interface : [`docs/GUIDE_UTILISATION.md`](docs/GUIDE_UTILISATION.md)
- Rapport de tests Phase 4 : [`docs/RAPPORT_TESTS_PHASE4.md`](docs/RAPPORT_TESTS_PHASE4.md)

> **Avertissement sécurité (ISO 27001) :** Toute simulation d'attaque doit rester confinée au laboratoire isolé et autorisé (`lab/`).
