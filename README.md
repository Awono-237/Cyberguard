# CyberGuard - Plateforme intelligente hybride de détection des cyberattaques

CyberGuard est une plateforme Python de détection d'intrusions réseau et applicatives combinant une architecture **CNN-LSTM empilée à 3 blocs (Halbouni et al., IEEE Access 2022)** avec un **Moteur de Règles Expertes Neuro-Symboliques** et une **Fusion Adaptative** ($\alpha(x) = \sigma(\boldsymbol{\beta}^\top \mathbf{g}(x))$), évaluée sur **3 jeux de données réels** (**CIC-IDS2017**, **UNSW-NB15**, **WSN-DS**).

## Technologies & Fonctionnalités Clés

- **Langage :** Python 3.12 (`3.12.4`)
- **Interfaces Web (100 % figures codées dynamiquement, zéro image statique) :**
  - **Streamlit Cloud** (`app.py`, 7 pages modulaires + 19 figures Matplotlib dynamiques + 8 graphes opérationnels temps réel)
  - **Portail Web Vercel** (`public/index.html`, `public/app.js`, `public/figures.js` : 19 figures SVG dynamiques + proxy `/api/supabase`)
- **IA & Data Science :** TensorFlow (`2.21.0`), Keras (`3.15.1`), Scikit-learn (`1.9.1`), SciPy (`1.18.1`), Pandas (`3.1.1`), NumPy (`2.5.5`), Matplotlib
- **Base de données & Synchronisation :** **Supabase** (PostgreSQL REST : `alerts`, `analysis_runs`, `notification_history`, `app_settings` + résultats scientifiques `halbouni_hybrid_results_v1`) avec repli SQLite local
- **Notifications & Référentiels :** SMTP (`smtplib`), API SMS Brevo/HTTP, cartographie **MITRE ATT&CK** justifiée & bonnes pratiques ISO 27001
- **Simulation isolée :** **Docker Compose** (`lab/docker-compose.yml`, 3 conteneurs sur réseau interne `internal: true`) ou repli local `127.0.0.1`

## Livrables Scientifiques Jury (Prêts à envoyer)

- [`CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.pdf`](CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.pdf) : Dossier académique A4 (22 pages, 20 figures, 35 tableaux, 56 encadrés d'analyse, Éq. 1–11)
- [`CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.ipynb`](CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.ipynb) : Notebook Jupyter compilé **100 % hors-ligne & autonome** (20 figures codées en direct en Matplotlib)
- [`docs/CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.html`](docs/CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.html) : Version HTML interactive autonome
- [`docs/RAPPORT_METHODE_CNN_LSTM_REGLES_EXPERTES.md`](docs/RAPPORT_METHODE_CNN_LSTM_REGLES_EXPERTES.md) : Rapport scientifique complet

## Structure du projet

- [`app.py`](app.py) : point d'entrée Streamlit (`cyberguard/dashboard/views/`, `figures_catalog.py`, `charts.py`)
- `public/` & `api/supabase.js` : portail web Vercel, proxy Supabase et moteur SVG dynamique (`public/figures.js`)
- `cyberguard/halbouni_hybrid/` : méthodologie 3 datasets (`datasets.py`, `models.py`, `expert_rules.py`, `metrics.py`)
- `cyberguard/datasets/`, `cyberguard/ai/`, `cyberguard/rules/`, `cyberguard/evaluation/`, [`cyberguard/pipeline.py`](cyberguard/pipeline.py) : cœur hybride et persistance
- `cyberguard/network/`, `cyberguard/web/`, `cyberguard/mitre/`, `cyberguard/alerts/` : surveillance réseau/web, MITRE ATT&CK, stockage Supabase/SQLite et notifications SMTP/SMS
- `lab/` : laboratoire de simulation isolé Docker (`Dockerfile`, `docker-compose.yml`, cibles et scénarios)
- `scripts/` : reproduction complète (`run_halbouni_hybrid_study.py`, `generate_halbouni_figures.py`, `build_halbouni_report.py`, `build_halbouni_notebook.py`)
- `tests/` : suite complète de tests unitaires et d'intégration (`pytest`, 42 tests)

## Commandes exactes de démarrage

```powershell
# 1. Activer l'environnement virtuel
.\.venv\Scripts\Activate.ps1

# 2. Configurer Supabase / SMTP / SMS (sans exposer de secrets)
Copy-Item .env.example .env

# 3. Lancer la suite complète de tests automatisés
.\.venv\Scripts\python.exe -m pytest -v tests/

# 4. Exécuter les simulations isolées avec Docker
docker compose -f lab/docker-compose.yml up --no-build --abort-on-container-exit

# 5. Démarrer l'interface web Streamlit CyberGuard
.\.venv\Scripts\streamlit.exe run app.py
```

Documentation détaillée :
- Installation sous Windows : [`docs/GUIDE_INSTALLATION_WINDOWS.md`](docs/GUIDE_INSTALLATION_WINDOWS.md)
- Déploiement Cloud (Streamlit, Vercel, Supabase) : [`docs/GUIDE_DEPLOIEMENT_CLOUD.md`](docs/GUIDE_DEPLOIEMENT_CLOUD.md)
- Utilisation de l'interface : [`docs/GUIDE_UTILISATION.md`](docs/GUIDE_UTILISATION.md)

> **Avertissement sécurité (ISO 27001) :** Toute simulation d'attaque doit rester confinée au laboratoire isolé et autorisé (`lab/`).
