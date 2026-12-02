# Guide de déploiement Cloud — CyberGuard (Application Streamlit complète)

Ce guide explique comment déployer **exactement la même application CyberGuard qu'en local** (`app.py`, les 7 onglets Streamlit, le moteur CNN-LSTM TensorFlow `cicids` / `unsw` inclus dans `models/`, les graphiques Matplotlib et la base Supabase).

> **Note Vercel :** Vercel ne peut pas exécuter `streamlit run app.py` ni embarquer `tensorflow==2.21.0` (absence de WebSocket persistant Streamlit et limite serverless de ~250 Mo). Utilisez **Streamlit Community Cloud** ou un conteneur **Docker** (Render, Railway, Hugging Face Spaces, VPS).

---

## Option A — Streamlit Community Cloud (gratuit, recommandé, 2 minutes)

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

## Option B — Conteneur Docker (Render, Railway, Hugging Face Spaces, VPS)

Le dépôt inclut désormais [Dockerfile](../Dockerfile), [.dockerignore](../.dockerignore) et [render.yaml](../render.yaml) basés sur `python:3.12-slim`.

### Test local Docker
```powershell
docker build -t cyberguard-soc .
docker run --rm -p 8501:8501 --env-file .env cyberguard-soc
```

### Déploiement Render / Railway
1. Connectez le dépôt `Awono-237/Cyberguard` en tant que **Web Service (Docker)** (ou utilisez [render.yaml](../render.yaml) sur Render ; prévoir au moins `2 Go` de RAM pour `TensorFlow 2.21.0`).
2. Ajoutez les mêmes variables d'environnement (`SUPABASE_URL`, `SUPABASE_KEY`, paramètres `SMTP_*`) dans les **Environment Variables** du service.
