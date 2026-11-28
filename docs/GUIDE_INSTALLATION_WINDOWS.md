# Guide d'installation et de lancement sous Windows — CyberGuard

## 1. Prérequis système
- **Système d'exploitation :** Windows 10 / Windows 11 (64 bits).
- **Python :** Python 3.12 (vérifié sur `3.12.4`).
- **Docker Desktop (optionnel pour le mode conteneurisé du laboratoire) :** requis uniquement si vous souhaitez exécuter les cibles dans des conteneurs Linux isolés (`lab/docker-compose.yml`). Sans Docker, le laboratoire bascule automatiquement en mode cible isolée éphémère sur `127.0.0.1`.

---

## 2. Installation de l'environnement Python

Ouvrez PowerShell dans le dossier `CyberGuard` :

```powershell
# 1. Créer l'environnement virtuel (si absent)
python -m venv .venv

# 2. Activer l'environnement virtuel
.\.venv\Scripts\Activate.ps1

# 3. Mettre à jour pip et installer les dépendances validées
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Configuration sécurisée (`.env`)

Conformément aux bonnes pratiques **ISO 27001**, aucun secret n'est stocké dans le code source :

```powershell
Copy-Item .env.example .env
```

Éditez `.env` uniquement avec vos paramètres de test :
- `CYBERGUARD_ALERTS_DB` : chemin de la base SQLite locale (défaut `data/cyberguard_alerts.db`).
- `CYBERGUARD_DEDUP_SECONDS` : fenêtre de déduplication (défaut `300`).
- `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`, `ALERT_EMAIL_TO` : pour l'envoi d'e-mails SMTP.
- `SMS_API_URL`, `SMS_API_KEY`, `SMS_SENDER`, `ALERT_SMS_TO` : pour l'envoi de SMS via API REST.

---

## 4. Entraînement initial des modèles (si `models/` est vide)

```powershell
# Exemple en mode démonstration isolé (ou avec --data_path vers vos CSV CICIDS2017/UNSW-NB15)
.\.venv\Scripts\python.exe -m cyberguard.pipeline --dataset cicids --demo --n_demo 20000 --epochs 25
```

---

## 5. Lancement de l'interface Streamlit et des tests

```powershell
# Exécuter l'ensemble des tests automatisés
.\.venv\Scripts\python.exe -m pytest -v tests/

# Démarrer l'interface web Streamlit
.\.venv\Scripts\streamlit.exe run app.py
```

L'application est ensuite accessible localement sur `http://localhost:8501`.
