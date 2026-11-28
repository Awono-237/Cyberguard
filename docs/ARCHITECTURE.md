# Architecture technique actualisée — CyberGuard

Ce document présente l'architecture modulaire de **CyberGuard** alignée sur les technologies validées : **Python, Streamlit, TensorFlow/Keras, Scikit-learn, Pandas, NumPy, SMTP, API SMS, Docker, MITRE ATT&CK et ISO 27001** (sans Django, FastAPI ni React).

---

## 1. Vue d'ensemble de l'architecture

```mermaid
flowchart TB
    subgraph UI ["Interface Web — Streamlit (cyberguard/dashboard)"]
        D1["Vue générale & KPIs"]
        D2["Surveillance réseau"]
        D3["Surveillance web"]
        D4["Importation Datasets (CSV)"]
        D5["Résultats & Alertes + MITRE ATT&CK"]
        D6["Statistiques, Rapports & Labo"]
    end

    subgraph Core ["Moteurs d'analyse (Python)"]
        NET["Surveillance réseau\ncyberguard/network"]
        WEB["Surveillance web\ncyberguard/web"]
        DS["Gestion Datasets\n(CICIDS2017 / UNSW-NB15)\ncyberguard/datasets"]
        AI["Branche IA CNN-LSTM\n(TensorFlow / Keras / Scikit-learn)\ncyberguard/ai"]
        RULES["Moteur de règles expertes\n(Statiques + Dynamiques)\ncyberguard/rules"]
        FUS["Fusion adaptative & Arbitrage"]
    end

    subgraph Enrichment ["Enrichissement & Notifications"]
        MITRE["Référentiel MITRE ATT&CK\ncyberguard/mitre"]
        ALR["Gestion des alertes & Gravité\ncyberguard/alerts"]
        SMTP["Notification E-mail (SMTP)"]
        SMS["Notification SMS (API HTTP)"]
    end

    subgraph Storage ["Persistance locale & Config (ISO 27001)"]
        DB["Stockage local SQLite / JSON\n(alertes, règles dynamiques, historique)"]
        MOD["Artefacts modèles\n(models/)"]
        LAB["Laboratoire Docker isolé\n(lab/)"]
    end

    UI <--> Core
    LAB --> NET
    LAB --> WEB
    DS --> AI
    DS --> RULES
    NET --> AI
    NET --> RULES
    WEB --> RULES
    AI <--> MOD
    AI --> FUS
    RULES --> FUS
    FUS --> ALR
    ALR <--> MITRE
    ALR --> DB
    ALR --> SMTP
    ALR --> SMS
    RULES <--> DB
```

> **Principe de séparation réseau / web :** Conformément à l'audit, le modèle `CNN-LSTM` existant opère sur des caractéristiques de flux réseau (CICIDS2017 / UNSW-NB15). Les événements **web** (requêtes HTTP, payloads SQLi/XSS/Directory Traversal) ne sont **jamais mélangés directement** aux vecteurs réseau : ils sont traités par le module dédié `cyberguard/web` et ses règles expertes HTTP avant d'être corrélés au niveau des alertes et du référentiel MITRE ATT&CK.

---

## 2. Structure des dossiers du projet

```text
CyberGuard/
├── ids_hybride_cnn_lstm.py       # Modèle hybride existant (conservé intact après audit)
├── requirements.txt              # Dépendances Python vérifiées et compatibles
├── .gitignore                    # Exclusions (.venv, .env, datasets bruts, modèles)
├── README.md                     # Documentation générale de démarrage
├── config/
│   └── __init__.py               # Paramètres applicatifs, seuils, config SMTP/SMS (.env)
├── cyberguard/
│   ├── __init__.py
│   ├── network/                  # Surveillance réseau (PortScan, DoS/DDoS, Brute Force, anomalies)
│   ├── web/                      # Surveillance web (SQLi, XSS, Directory Traversal, HTTP suspect)
│   ├── datasets/                 # Import CSV, CICIDS2017, UNSW-NB15, prétraitement & normalisation
│   ├── ai/                       # Intégration CNN-LSTM (TensorFlow/Keras), entraînement & évaluation
│   ├── rules/                    # Règles expertes statiques (R0–R11 + HTTP) et dynamiques + fusion
│   ├── mitre/                    # Mapping tactiques & techniques MITRE ATT&CK
│   ├── alerts/                   # Gravité, déduplication, historique, notifications SMTP & API SMS
│   └── dashboard/                # Pages et composants de l'interface Streamlit
├── data/
│   ├── raw/                      # Datasets bruts CICIDS2017 / UNSW-NB15 (ignorés par Git)
│   └── processed/                # Données prétraitées et fenêtres temporelles
├── models/                       # Modèles sauvegardés (.keras), scalers, règles calibrées
├── lab/                          # Environnements Docker isolés pour simulations réseau & web
├── docs/
│   ├── AUDIT_MODELE.md           # Rapport d'audit du script existant
│   └── ARCHITECTURE.md           # Architecture technique actualisée (ce document)
└── tests/                        # Tests unitaires et fonctionnels (pytest)
```

---

## 3. Rôle de chaque module

| Module | Rôle et périmètre | Technologies principales |
|---|---|---|
| `cyberguard/network` | Analyse des flux réseau : détection des scans de ports, DoS/DDoS, Brute Force (FTP/SSH) et comportements réseau anormaux ; préparation des fenêtres temporelles (`W=10`). | Pandas, NumPy |
| `cyberguard/web` | Analyse des requêtes/journaux HTTP : détection de SQL Injection, XSS, Directory Traversal et anomalies HTTP (User-Agent, codes d'erreur, fréquence). | Python (`re`, `urllib`), Pandas |
| `cyberguard/datasets` | Importation CSV, support de CICIDS2017 et UNSW-NB15, nettoyage (`NaN`/`inf`, doublons), encodage déterministe, normalisation `MinMaxScaler`, découpage train/val/test sans fuite. | Pandas, NumPy, Scikit-learn |
| `cyberguard/ai` | Encapsulation du modèle `CNN-LSTM` audité, entraînement offline, évaluation multiclasse (Accuracy, F1, FAR, FNR, ROC/AUC), sérialisation et inférence. | TensorFlow, Keras, Scikit-learn |
| `cyberguard/rules` | Moteur hybride de règles expertes : règles statiques calibrées (`R0–R11` réseau + signatures web) et règles dynamiques éditables, fusion adaptative avec la branche IA pour réduire le FAR. | NumPy, SciPy |
| `cyberguard/mitre` | Association automatique de chaque détection (réseau et web) aux tactiques et techniques **MITRE ATT&CK** (ex. `T1046`, `T1110`, `T1498`, `T1190`, `T1059`). | Python (`json` / dictionnaire structuré) |
| `cyberguard/alerts` | Classification par niveau de gravité (Critique, Élevé, Moyen, Faible), journalisation, envoi d'alertes par **e-mail (SMTP)** et **SMS (API HTTP)**, historique des notifications. | `smtplib`, `email.message`, `requests`, `sqlite3` (stdlib) |
| `cyberguard/dashboard` | Tableau de bord **Streamlit** multi-vues : vue générale, surveillance réseau, surveillance web, import datasets, résultats de détection, gestion des alertes et rapports. | Streamlit, Matplotlib, Seaborn |
| `lab/` | Conteneurs **Docker** isolés (réseau dédié interne sans accès externe) pour exécuter des simulations réseau et web contrôlées et analyser les événements générés. | Docker, Docker Compose |
| `config/` | Chargement sécurisé des paramètres et secrets (identifiants SMTP, clé API SMS, seuils) via variables d'environnement. | `python-dotenv`, `os.environ` |

---

## 4. Correspondance initiale MITRE ATT&CK (prévue)

| Catégorie CyberGuard | Tactique MITRE ATT&CK | Technique(s) associée(s) |
|---|---|---|
| Scan de ports (`PortScan`, `Reconnaissance`) | Reconnaissance (`TA0043`) / Discovery (`TA0007`) | `T1046` — Network Service Discovery |
| Brute Force (`FTP-Patator`, `SSH-Patator`) | Credential Access (`TA0006`) | `T1110` — Brute Force |
| DoS / DDoS (`DDoS`, `DoS Hulk`, `GoldenEye`, `DoS lent`) | Impact (`TA0040`) | `T1498` — Network Denial of Service / `T1499` — Endpoint DoS |
| Bot / C2 (`Bot`) | Command and Control (`TA0011`) | `T1071` — Application Layer Protocol |
| SQL Injection / Exploits web | Initial Access (`TA0001`) | `T1190` — Exploit Public-Facing Application |
| XSS | Execution (`TA0002`) / Initial Access (`TA0001`) | `T1059.007` — JavaScript |
| Directory Traversal | Collection (`TA0009`) / Discovery (`TA0007`) | `T1083` — File and Directory Discovery |

---

## 5. Prise en compte des bonnes pratiques ISO 27001

- **A.8.15 / Journalisation :** Chaque alerte, règle déclenchée (score IA, poids $\alpha$, justification) et notification envoyée (SMTP/SMS) est journalisée avec horodatage.
- **A.8.24 / A.5.17 / Gestion des secrets :** Les mots de passe SMTP et clés d'API SMS ne sont jamais écrits en dur dans le code ; ils sont lus depuis des variables d'environnement (`.env` exclu via `.gitignore`).
- **A.8.31 / Séparation des environnements :** Le laboratoire de simulation (`lab/`) est strictement isolé dans des réseaux Docker dédiés, séparé des données et configurations applicatives.
- **A.8.9 / Gestion de la configuration :** Versions des dépendances figées dans `requirements.txt` et gestion modulaire des règles dynamiques avec traçabilité.
- **A.5.24–A.5.26 / Gestion des incidents :** Classification par gravité, statuts de traitement des alertes et conservation d'un historique complet.

---

## 6. Dépendances nécessaires et compatibilité

Les bibliothèques ciblent **Python 3.12** dans l'environnement virtuel `.venv` :
- **Interface :** `streamlit`
- **Deep Learning :** `tensorflow`, `keras`
- **Machine Learning & Data :** `scikit-learn`, `pandas`, `numpy`, `scipy`, `imbalanced-learn`, `matplotlib`, `seaborn`
- **Notifications & Configuration :** `requests` (API SMS), `smtplib` (intégré à Python pour SMTP), `sqlite3` (intégré à Python pour l'historique léger), `python-dotenv`
- **Tests :** `pytest`

> **Constat sur la machine actuelle :** `docker` n'est pas encore installé sur le poste Windows (`docker --version` introuvable). Le laboratoire de simulation nécessitera l'installation de Docker Desktop (ou un hôte Docker Linux) lors de la phase dédiée.

---

## 7. Difficultés techniques anticipées

1. **Séparation stricte des caractéristiques réseau et web :** Le modèle `CNN-LSTM` existant attend 30–32 variables de flux réseau. Un trafic web HTTP ne possède pas ces statistiques ; il faut donc maintenir un pipeline de détection web indépendant (règles HTTP + heuristiques dédiées) et fusionner les résultats uniquement au niveau des alertes/MITRE ATT&CK.
2. **Correction des biais du script existant :** L'extraction des composants depuis `ids_hybride_cnn_lstm.py` doit corriger la fuite lors du split, le fenêtrage SMOTE, `pure_tr`, `R3` et le hachage non déterministe.
3. **Gestion d'état Streamlit :** Streamlit ré-exécute le script à chaque interaction utilisateur. Le modèle `CNN-LSTM` et les artefacts devront être mis en cache via `@st.cache_resource` pour éviter de recharger TensorFlow à chaque clic.
4. **Contraintes réseau lors de l'installation de TensorFlow :** Le paquet `tensorflow` (~300+ Mo) nécessite une connexion stable sur le poste lors du téléchargement initial.

---

## 8. Prochaines étapes (après validation)

1. **Lot 1 — Cœur Datasets, IA & Règles :** Extraire et corriger les composants de `ids_hybride_cnn_lstm.py` dans `cyberguard/datasets`, `cyberguard/ai` et `cyberguard/rules` (+ persistance des artefacts).
2. **Lot 2 — Surveillance Réseau, Web & MITRE ATT&CK :** Implémenter `cyberguard/network`, `cyberguard/web` et le mapper `cyberguard/mitre`.
3. **Lot 3 — Alertes, Notifications SMTP/SMS & Stockage :** Implémenter `cyberguard/alerts` avec niveaux de gravité, `smtplib`, client API SMS et historique.
4. **Lot 4 — Tableau de bord Streamlit :** Construire les pages Streamlit dans `cyberguard/dashboard` + point d'entrée `app.py`.
5. **Lot 5 — Laboratoire Docker isolé & Tests :** Préparer `lab/docker-compose.yml` pour des simulations réseau/web autorisées et compléter la suite `tests/`.
