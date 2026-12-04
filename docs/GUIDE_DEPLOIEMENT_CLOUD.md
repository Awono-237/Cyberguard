# Guide de déploiement Cloud - CyberGuard (Sans Docker obligatoire)

Ce guide explique comment déployer **exactement la même application CyberGuard qu'en local** (`app.py`, les 7 onglets Streamlit, le moteur CNN-LSTM TensorFlow `cicids` / `unsw` inclus dans `models/`, les graphiques Matplotlib et la base Supabase) **directement en Python, sans avoir besoin de Docker**.

> **À noter :** Aucun test Docker n'est nécessaire pour le déploiement en ligne ni pour la page **Laboratoire isolé** (qui exécute automatiquement les scénarios réseau et web directement en Python isolé).

---

## Option A - Streamlit Community Cloud (gratuit, sans Docker, 2 minutes)

1. Ouvrez [https://share.streamlit.io](https://share.streamlit.io) et connectez votre compte GitHub.
2. Cliquez sur **Create app → Yup, I have an app** :
   - **Repository :** `Awono-237/Cyberguard`
   - **Branch :** `main`
   - **Main file path :** `app.py`
3. Cliquez sur **Advanced settings** :
   - **Python version :** sélectionnez **`3.12`** (indispensable pour `tensorflow==2.21.0`).
   - Dans **Secrets**, collez vos variables au format TOML (à partir de votre `.env` local, sans jamais les publier sur Git) :
     ```toml
     SUPABASE_URL = "https://votre-projet.supabase.co"
     SUPABASE_KEY = "sb_publishable_..."

     SMTP_HOST = "smtp.gmail.com"
     SMTP_PORT = "587"
     SMTP_USER = "votre-email@gmail.com"
     SMTP_PASSWORD = "votre-mot-de-passe-application"
     SMTP_USE_TLS = "true"
     SMTP_FROM = "votre-email@gmail.com"
     ALERT_EMAIL_TO = "destinataire@exemple.com"
     ```
4. Cliquez sur **Deploy!**.
5. Une fois lancé, l'interface cloud charge automatiquement `models/cicids/` et `models/unsw/` (`Modèles IA : cicids, unsw`) et vos alertes enregistrées dans **Supabase**.

---

## Option B - Render en Python natif (sans Docker)

Le fichier [render.yaml](../render.yaml) est configuré en **Python natif** (`runtime: python`, sans Docker) :

1. Dans Render, créez un **Web Service** connecté à `Awono-237/Cyberguard` (branche `main`).
2. Paramètres de build et démarrage :
   - **Runtime :** `Python 3`
   - **Build Command :** `pip install -r requirements.txt`
   - **Start Command :** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
3. Dans **Environment Variables**, ajoutez :
   - `PYTHON_VERSION` = `3.12.4`
   - `SUPABASE_URL`, `SUPABASE_KEY` et vos variables `SMTP_*` / `ALERT_EMAIL_TO`.
4. Choisissez un plan disposant d'au moins **2 Go de RAM** (`Standard`) pour exécuter `TensorFlow 2.21.0` sans erreur mémoire.
