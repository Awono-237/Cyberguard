# Guide d'utilisation — Plateforme CyberGuard

## 1. Navigation générale

L'interface Streamlit (`app.py`) propose 7 sections dans le menu latéral gauche :

1. **Tableau de bord :** Vue consolidée des événements analysés, alertes par gravité (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `INFO`), répartition réseau/web/simulation, évolution temporelle et dernières alertes enregistrées dans SQLite.
2. **Surveillance réseau :**
   - Sélectionnez le modèle hybride (`cicids` ou `unsw`) ou le mode comportemental seul.
   - Importez un fichier CSV compatible CICIDS2017/UNSW-NB15 ou un journal Zeek `conn.log` (TSV ou JSON).
   - Cliquez sur **Lancer l'analyse réseau**. Si le fichier ne couvre pas au moins 70 % des variables attendues par le CNN-LSTM (cas d'un `conn.log` Zeek brut), l'interface l'indique explicitement et exécute uniquement le détecteur comportemental réseau.
3. **Surveillance web :**
   - Importez un journal HTTP (Apache, Nginx, JSONL ou CSV).
   - Ce module est **indépendant du CNN-LSTM réseau** : il extrait des caractéristiques HTTP dédiées et détecte `SQL Injection`, `XSS`, `Directory Traversal`, `Brute Force HTTP` et `Comportement HTTP suspect`, en affichant les preuves exactes de chaque détection.
4. **Gestion des alertes :**
   - Filtrez les alertes SQLite par gravité, origine (`surveillance_reseau`, `surveillance_web`, `dataset`, `simulation`), catégorie et période.
   - Consultez le détail d'une alerte, modifiez son statut de traitement (`nouvelle`, `en_cours`, `confirmee`, `faux_positif`, `resolue`) et vérifiez l'historique des notifications (`SENT`, `FAILED`, `NOT_CONFIGURED`, `SKIPPED_DEDUP`).
5. **Référentiel MITRE ATT&CK :**
   - Consultez les tactiques et techniques attribuées avec leur justification technique.
   - Vérifiez séparément les événements sans mapping MITRE (lorsque les preuves sont insuffisantes).
6. **Évaluation des performances :**
   - Comparez `CNN-LSTM seul`, `Règles expertes seules`, `Fusion fixe` et `Hybride` (`Accuracy`, `Precision`, `Recall`, `F1`, `FAR`, `FNR`).
   - Un bandeau d'avertissement distingue toujours les métriques issues de jeux synthétiques de celles mesurées sur des données réelles. Vous pouvez également importer un CSV réel labellisé pour évaluer le modèle.
7. **Paramètres & Laboratoire :**
   - Vérifiez l'état des configurations SMTP/SMS (sans jamais afficher les mots de passe ou clés API), ajustez la fenêtre de déduplication, contrôlez l'état des composants et lancez/nettoyez les simulations isolées.

---

## 2. Utilisation sécurisée du laboratoire de simulation

- Les simulations réseau (`PortScan`, `Brute Force`, `DoS/DDoS`, flux lents anormaux) et web (`SQLi`, `XSS`, `Directory Traversal`, `Brute Force HTTP`) doivent être lancées **uniquement** sur le laboratoire isolé (`lab/docker-compose.yml` avec réseau interne `internal: true`, ou cibles éphémères `127.0.0.1`).
- Tous les événements générés sont étiquetés `origin="simulation"`.
- Après chaque campagne de test, cliquez sur **Arrêter & nettoyer le laboratoire** (ou exécutez `docker compose -f lab/docker-compose.yml down -v`) pour supprimer les journaux temporaires et conteneurs.
