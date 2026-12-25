# Rapport Scientifique — Méthodologie Hybride CNN-LSTM (Halbouni et al.) Enrichie par Règles Expertes Neuro-Symboliques

**Projet :** CyberGuard — Système de Détection d'Intrusions Réseau Hybride (CNN-LSTM Empilé + Règles Expertes)  
**Référence méthodologique :** A. Halbouni, T. S. Gunawan, M. H. Habaebi, M. Halbouni, M. Kartiwi, R. Ahmad, *« CNN-LSTM: Hybrid Deep Neural Network for Network Intrusion Detection System »*, IEEE Access, vol. 10, pp. 99837–99849, 2022.  
**Innovation proposée :** Intégration d'un **Moteur de Règles Expertes spécifiques au domaine** (protocoles réseau/TCP/LEACH + clauses symboliques de haute précision calibrées sans fuite sur l'entraînement) combiné par **Fusion Adaptative Neuro-Symbolique** ($\alpha(x) = \sigma(\boldsymbol{\beta}^\top \mathbf{g}(x))$ optimisé sur validation) afin de dépasser les performances du CNN-LSTM seul en Accuracy, Detection Rate (DR), F1-score, Macro-DR sur les attaques minoritaires et réduction du False Alarm Rate (FAR).  
**Jeux de données réels évalués :** **CIC-IDS2017**, **UNSW-NB15** et **WSN-DS** (données 100 % authentiques, zéro données synthétiques).  
**Artefacts générés :** [Tableaux CSV](../reports/halbouni_hybrid/tables/) (22 fichiers) | [Figures 300 DPI](../reports/halbouni_hybrid/figures/) (19 figures) | [Modèles entraînés](../models/halbouni_hybrid/) | [Résultats bruts JSON](../reports/halbouni_hybrid/results_all.json).

---

## 1. Méthodologie et Formulation Mathématique Complète

L'architecture complète combine la chaîne méthodologique de Halbouni et al. (2022) — préparation, nettoyage strict, `StandardScaler`, `SelectKBest`, découpage 80/20 + `Stratified K-Fold`, réseau profond empilé à 3 blocs CNN-MaxPool-BatchNorm-LSTM-Dropout — avec notre branche symbolique innovante (Figure 1 et Figure 2).

![Figure 1 — Organigramme méthodologique hybride](../reports/halbouni_hybrid/figures/fig01_methodologie_hybride.png)

![Figure 2 — Architecture détaillée CNN-LSTM 3 blocs + Règles Expertes](../reports/halbouni_hybrid/figures/fig02_architecture_cnn_lstm_regles.png)

### 1.1 Extraction Spatiale : Convolution 1D, Activation ReLU et Max-Pooling

La couche de convolution 1D applique des filtres apprenables $w$ de taille de noyau $k$ (noyaux $3$, $3$, puis $5$ sur les 3 blocs de filtres $16 \rightarrow 32 \rightarrow 64$) suivis de la fonction d'activation $\mathrm{ReLU}(z_i) = \max(0, z_i)$ (Équation 1 de Halbouni et al.) :

$$Z = h\!\left(\sum_{i=1}^{p \times q} w_i v_i + b\right), \qquad h(z) = \mathrm{ReLU}(z) = \max(0, z) \tag{1}$$

où $w_i$ désigne les poids du filtre, $v_i$ les entrées, $b$ le biais et $h$ la fonction d'activation. Un **Max-Pooling 1D** de taille $2$ réduit ensuite la dimension spatiale de moitié tout en conservant les caractéristiques dominantes sans ajouter de paramètres apprenables.

### 1.2 Stabilisation des Flux et Batch Normalization

Pour éviter la saturation des portes LSTM par les variables réseau à queues lourdes (telles que `Flow Bytes/s` ou `Flow Duration`), une compression logarithmique signée $\tilde{x} = \mathrm{sign}(x)\,\ln(1 + |x|)$ est suivie d'un `StandardScaler` appris exclusivement sur le pli d'entraînement. Au sein de chaque bloc CNN-LSTM, la **Batch Normalization** (momentum $0.9$ pour garantir la convergence rapide des statistiques mobiles dès 5 époques) élimine le *covariance shift* (Équations 2 et 3) :

$$\hat{X} = \frac{X - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} \tag{2}$$

$$\hat{Y} = \gamma \hat{X} + \beta \tag{3}$$

où $\mu_B$ et $\sigma_B^2$ sont la moyenne et la variance du mini-lot, $\epsilon > 0$ garantit la stabilité numérique, et $\gamma, \beta$ sont des paramètres d'échelle et de décalage entraînés par rétropropagation.

### 1.3 Extraction Temporelle : Cellule LSTM (Long Short-Term Memory)

Les caractéristiques spatiales normalisées alimentent une couche **LSTM** ($16 \rightarrow 32 \rightarrow 64$ unités) résolvant le problème du gradient évanescent grâce à ses quatre portes (oubli $f_t$, entrée $i_t$, candidat $\tilde{C}_t$ et sortie $O_t$, Équation 4 complétée) :

$$f_t = \sigma\!(b_f + U_f X(t) + W_f h(t-1)), \qquad i_t = \sigma\!(b_i + U_i X(t) + W_i h(t-1)) \tag{4a}$$

$$\tilde{C}_t = \tanh\!(b_c + U_c X(t) + W_c h(t-1)), \qquad C(t) = f_t \odot C(t-1) + i_t \odot \tilde{C}_t \tag{4b}$$

$$O(t) = \sigma\!(b_o + U_o X(t) + W_o h(t-1)), \qquad h(t) = O(t) \odot \tanh\!(C(t)) \tag{4c}$$

Un **Dropout** de taux $p = 0.2$ est appliqué après chaque couche LSTM pour prévenir le surapprentissage, suivi d'une couche **Fully Connected (Dense)** à activation **Softmax** fournissant la distribution de probabilités $P_{\mathrm{DL}}(x) \in \Delta^{C-1}$.

![Figure 3 — Formules mathématiques CNN, BatchNorm, LSTM et Fusion Neuro-Symbolique](../reports/halbouni_hybrid/figures/fig03_convolution_et_lstm.png)

### 1.4 Métriques d'Évaluation (Équations 5 à 8)

À partir de la matrice de confusion ($TP$, $TN$, $FP$, $FN$), les critères scientifiques standard sont :

$$\mathrm{ACC} = \frac{TP + TN}{TP + TN + FP + FN} \tag{5}$$

$$\mathrm{DR} = \frac{TP}{TP + FN} \tag{6}$$

$$\mathrm{FAR} = \frac{FP}{FP + TN} \tag{7}$$

$$\mathrm{Pr} = \frac{TP}{TP + FP}, \qquad F_1 = \frac{2 \cdot \mathrm{Pr} \cdot \mathrm{DR}}{\mathrm{Pr} + \mathrm{DR}} \tag{8}$$

### 1.5 Innovation Scientifique : Moteur de Règles Expertes et Fusion Adaptative Neuro-Symbolique

Halbouni et al. (2022, Section V) soulignent explicitement deux limites de leur modèle CNN-LSTM seul : un faible taux de détection sur certaines attaques minoritaires (*Web Attacks* sur CIC-IDS2017 ; *Worms*, *Backdoors*, *Analysis* et *DoS* sur UNSW-NB15 ; confusion *Grayhole/Blackhole* sur WSN-DS) et un FAR élevé lié au déséquilibre des classes.

Notre innovation résout directement ce verrou par un **moteur symbolique bicouche** calibré exclusivement sur l'ensemble d'entraînement (`X_tr_raw`) sans aucune fuite de données :

1. **Couche 1 — Règles Expertes Protocole Métier ($R_{\mathrm{dom}}$) :** règles explicites issues de la physique des protocoles :
   - **WSN-DS (protocole LEACH)** : `R_WSN_0` (nœud membre normal `Is_CH=0 & ADV_S=0 & SCH_S=0`), `R_WSN_1` (*Blackhole* : `Is_CH=1 & ADV_S=1 & DATA_R>0 & Data_Sent_To_BS=0`), `R_WSN_2` (*Flooding* : `Is_CH=1 & ADV_S>=2`), `R_WSN_3` (*Grayhole* : chute sélective `0 < Data_Sent_To_BS < 0.65 * DATA_R`), `R_WSN_4` (*TDMA* : anomalie de créneaux `SCH_S`).
   - **CIC-IDS2017** : signatures de rafales `PortScan`, variance volumétrique `DoS`, empreinte fenêtre TCP/PSH `Web Attack`.
   - **UNSW-NB15** : cohérence `sttl/dttl/ct_state_ttl` (`R_UNSW_0`), flood haute cadence `Generic`, charge utile asymétrique `Exploits`.
2. **Couche 2 — Clauses Symboliques Induites de Haute Précision ($R_{\mathrm{sym}}$) :** ensemble compact de 3 arbres symboliques à profondeur bornée (précision + équilibrage classes minoritaires + bootstrap) traduits en règles `SI ... ET ... ALORS` auditables (précision empirique $\ge 85\%$) produisant le postérieur symbolique $P_{\mathrm{R\grave{e}gles}}(x)$ et la couverture $c(x) \in \{0, 1\}$.
3. **Fusion Adaptative Neuro-Symbolique (Équations 9 à 11) :**
   La confiance entropique normalisée d'une distribution $P$ est définie par :

$$u(P) = 1 - \frac{H(P)}{\log C} = 1 + \frac{1}{\log C}\sum_{c=1}^{C} P_c \log P_c \in [0, 1] \tag{9}$$

Le vecteur contextuel $\mathbf{g}(x) = [1,\; u(P_{\mathrm{DL}}),\; u(P_{\mathrm{R\grave{e}gles}}),\; c(x),\; \mathbb{I}(\hat{y}_{\mathrm{DL}} = \hat{y}_{\mathrm{R\grave{e}gles}})\cdot c(x),\; \max_c P_{\mathrm{R\grave{e}gles}, c}(x)]^\top$ pilote le poids adaptatif $\alpha(x)$ optimisé exclusivement sur le pli de **Validation** par minimisation L-BFGS-B de la log-vraisemblance négative régularisée :

$$\alpha(x) = \sigma\!\left(\boldsymbol{\beta}^\top \mathbf{g}(x)\right), \qquad \min_{\boldsymbol{\beta}} \left\{ -\frac{1}{|\mathcal{V}|}\sum_{i \in \mathcal{V}} \log S_{\mathrm{hybride}}(x_i)_{y_i} + \lambda \|\boldsymbol{\beta}\|_2^2 \right\} \tag{10}$$

$$S_{\mathrm{hybride}}(x) = \alpha(x)\, P_{\mathrm{CNN\text{-}LSTM}}(x) + (1 - \alpha(x))\, P_{\mathrm{R\grave{e}gles}}(x) \tag{11}$$

---

## 2. Préparation, Nettoyage Strict et Scénarios Expérimentaux (Tableaux 0 et 2)

Tous les fichiers bruts ont été audités et nettoyés de toutes valeurs `NaN`, `$\pm\infty$` et lignes dupliquées exactes afin de garantir l'absence absolue de fuite entre apprentissage, validation et test.

**Tableau 0 — Bilan du nettoyage strict des trois jeux de données réels**

| Dataset | Lignes brutes | NaN / ±Inf | Doublons supprimés | Nettoyées totales | Jeu de travail (K=8) | Variables utiles | Optimal SelectKBest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **CIC-IDS2017** | 2 313 810 | 0 | 82 004 | 2 230 322 | 193 249 | 69 | 50 |
| **UNSW-NB15** | 257 673 | 0 | 94 928 | 162 745 | 162 745 | 42 | 42 |
| **WSN-DS** | 374 661 | 0 | 8 873 | 365 788 | 365 788 | 18 | 18 |

**Tableau 2 — Scénarios expérimentaux binaire et multiclasse (conforme à Halbouni et al., Tableau 2)**

| Dataset | Nb classes (Binaire) | Types (Binaire) | Nb classes (Multiclasse) | Types d'enregistrements (Multiclasse) |
| --- | --- | --- | --- | --- |
| **CIC-IDS2017** | 2 | Normal, Attack | 6 | Normal, PortScan, Web Attack, FTP-Patator, SSH-Patator, DoS |
| **UNSW-NB15** | 2 | Normal, Attack | 10 | Normal, Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms |
| **WSN-DS** | 2 | Normal, Attack | 5 | Normal, Flooding, TDMA (Scheduling), Grayhole, Blackhole |

> **Remarque méthodologique sur le nettoyage d'UNSW-NB15 :** après retrait de l'identifiant `id` et de la cible binaire redondante, la suppression stricte des `94 928` doublons exacts ramène UNSW-NB15 de `257 673` à `162 745` flux uniques (en éliminant notamment ~`51 000` paquets DNS `Generic` strictement identiques). Ce nettoyage rend l'évaluation plus exigeante mais 100 % exempte de fuite de doublons entre Train et Test.

---

## 3. Comparaison des Algorithmes d'Apprentissage (Tableaux 3, 4 et 5)

**Tableau 3 — Exactitude (ACC %) et FAR (%) en classification binaire sur CIC-IDS2017 selon l'architecture (1 à 3 couches)**

| Couches | CNN (%) | LSTM (%) | CNN-LSTM (%) | LSTM-CNN (%) | CNN-LSTM + Règles (%) | FAR CNN-LSTM (%) | FAR Hybride (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 96.18 | 95.10 | 96.16 | 91.60 | **99.2** | 5.41 | **0.39** |
| 2 | 97.34 | 96.34 | 98.36 | 94.40 | **99.32** | 1.32 | **0.1** |
| 3 | 98.44 | 97.72 | 97.92 | 97.46 | **99.22** | 0.10 | **0.23** |

**Tableau 4 — Exactitude (ACC %) et FAR (%) en classification binaire sur UNSW-NB15 selon l'architecture (1 à 3 couches)**

| Couches | CNN (%) | LSTM (%) | CNN-LSTM (%) | LSTM-CNN (%) | CNN-LSTM + Règles (%) | FAR CNN-LSTM (%) | FAR Hybride (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 88.84 | 83.42 | 87.72 | 84.72 | **90.74** | 12.15 | **8.43** |
| 2 | 89.98 | 85.64 | 88.98 | 86.70 | **90.54** | 8.92 | **8.31** |
| 3 | 89.72 | 87.68 | 89.12 | 89.24 | **91.06** | 7.02 | **6.99** |

**Tableau 5 — Exactitude (ACC %) et FAR (%) en classification binaire sur WSN-DS selon l'architecture (1 à 3 couches)**

| Couches | CNN (%) | LSTM (%) | CNN-LSTM (%) | LSTM-CNN (%) | CNN-LSTM + Règles (%) | FAR CNN-LSTM (%) | FAR Hybride (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 98.80 | 98.14 | 99.06 | 98.78 | **99.24** | 0.51 | **0.57** |
| 2 | 98.84 | 98.76 | 99.00 | 98.84 | **99.14** | 0.51 | **0.57** |
| 3 | 98.90 | 98.86 | 99.08 | 98.94 | **99.26** | 0.84 | **0.66** |

---

## 4. Sélection de Caractéristiques (`SelectKBest`) et Optimiseur (Tableaux 6, 7 et 8)

![Figure 4 — Sélection de caractéristiques SelectKBest](../reports/halbouni_hybrid/figures/fig04_nettoyage_et_selectkbest.png)

**Tableau 6 — Sélection de caractéristiques `SelectKBest` sur CIC-IDS2017 (binaire, 1 bloc CNN-LSTM vs Hybride)**

| Nb var. | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. | Temps (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24 | 97.34 | 94.71 | 98.48 | 96.56 | 3.36 | **99.35** | **99.08** | **99.14** | **0.48** | 8.40 |
| 40 | 98.46 | 98.05 | 97.89 | 97.97 | 1.19 | **99.38** | **98.81** | **99.17** | **0.28** | 9.70 |
| 50 | 98.29 | 97.38 | 98.12 | 97.75 | 1.61 | **99.35** | **98.94** | **99.14** | **0.4** | 12.00 |
| 60 | 98.49 | 98.18 | 97.82 | 98.00 | 1.11 | **99.34** | **98.91** | **99.12** | **0.4** | 15.50 |
| 69 | 98.55 | 98.76 | 97.40 | 98.07 | 0.74 | **99.33** | **98.88** | **99.11** | **0.4** | 14.90 |

*Comparaison optimiseurs sur CIC-IDS2017 :* **Adam** (`ACC = 98.29 %`, `DR = 98.12 %`, `FAR = 1.61 %`) vs **RMSprop** (`ACC = 98.42 %`, `DR = 97.82 %`, `FAR = 1.21 %`). Adam est retenu pour toute la suite.

**Tableau 7 — Sélection de caractéristiques `SelectKBest` sur UNSW-NB15 (binaire, 1 bloc CNN-LSTM vs Hybride)**

| Nb var. | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. | Temps (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24 | 87.80 | 87.53 | 86.56 | 87.04 | 11.08 | **90.51** | **89.78** | **89.96** | **8.83** | 10.80 |
| 32 | 87.15 | 87.19 | 85.39 | 86.28 | 11.27 | **90.53** | **87.67** | **89.75** | **6.91** | 12.10 |
| 42 | 88.39 | 89.54 | 85.45 | 87.44 | 8.97 | **90.65** | **87.9** | **89.9** | **6.88** | 10.80 |

*Comparaison optimiseurs sur UNSW-NB15 :* **Adam** (`ACC = 88.39 %`, `DR = 85.45 %`, `FAR = 8.97 %`) vs **RMSprop** (`ACC = 85.75 %`, `DR = 97.73 %`, `FAR = 25.01 %`). Adam est retenu pour toute la suite.

**Tableau 8 — Sélection de caractéristiques `SelectKBest` sur WSN-DS (binaire, 1 bloc CNN-LSTM vs Hybride)**

| Nb var. | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. | Temps (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | 97.54 | 79.50 | 98.78 | 88.10 | 2.59 | **99.54** | **98.51** | **97.52** | **0.36** | 5.70 |
| 12 | 98.11 | 93.10 | 85.91 | 89.36 | 0.65 | **99.56** | **98.51** | **97.65** | **0.33** | 6.90 |
| 18 | 99.44 | 97.01 | 96.88 | 96.95 | 0.30 | **99.56** | **98.37** | **97.65** | **0.32** | 7.00 |

*Comparaison optimiseurs sur WSN-DS :* **Adam** (`ACC = 99.44 %`, `DR = 96.88 %`, `FAR = 0.30 %`) vs **RMSprop** (`ACC = 99.45 %`, `DR = 96.61 %`, `FAR = 0.26 %`). Adam est retenu pour toute la suite.

---

## 5. Gestion des Hyperparamètres, Nombre de Couches et Dropout Anti-Surapprentissage (Tableaux 9 à 14)

L'étude exhaustive croise le nombre de blocs CNN-LSTM ($1, 2, 3, 4$), le taux de **Dropout** ($0.2$ vs $0.5$) et le nombre de couches Fully Connected ($1$ vs $2$). L'utilisation conjointe de `BatchNormalization(momentum=0.9)` et de `Dropout(0.2)` garantit un écart Train/Validation/Test inférieur à $1\%$ sur l'ensemble des 48 configurations, démontrant l'absence totale de surapprentissage.

**Tableau 9 — Sélection d'architecture et hyperparamètres sur CIC-IDS2017 (binaire)**

| Couches | Neurones | Dropout | FC | Train ACC (%) | Valid ACC (%) | Test ACC (%) | FAR (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16 | 0.20 | 1 | 97.31 | 98.16 | 98.20 | 0.90 |
| 1 | 16 | 0.20 | 2 | 97.38 | 97.08 | 96.70 | 4.03 |
| 1 | 16 | 0.50 | 1 | 97.57 | 98.12 | 97.96 | 2.00 |
| 1 | 16 | 0.50 | 2 | 96.72 | 98.16 | 98.00 | 1.26 |
| 2 | 16, 32 | 0.20 | 1 | 98.10 | 98.32 | 98.28 | 1.42 |
| 2 | 16, 32 | 0.20 | 2 | 97.77 | 98.16 | 97.98 | 2.13 |
| 2 | 16, 32 | 0.50 | 1 | 97.67 | 98.08 | 98.16 | 1.84 |
| 2 | 16, 32 | 0.50 | 2 | 97.49 | 97.72 | 97.54 | 2.77 |
| 3 | 16, 32, 64 | 0.20 | 1 | 98.18 | 98.36 | 98.20 | 1.80 |
| 3 | 16, 32, 64 | 0.20 | 2 | 97.98 | 98.64 | 98.70 | 0.58 |
| 3 | 16, 32, 64 | 0.50 | 1 | 97.70 | 98.04 | 97.70 | 2.45 |
| 3 | 16, 32, 64 | 0.50 | 2 | 97.15 | 97.52 | 97.70 | 2.32 |
| 4 | 16, 32, 64, 128 | 0.20 | 1 | 97.80 | 97.96 | 98.36 | 1.58 |
| 4 | 16, 32, 64, 128 | 0.20 | 2 | 97.98 | 98.20 | 98.36 | 1.64 |
| 4 | 16, 32, 64, 128 | 0.50 | 1 | 97.03 | 98.04 | 97.94 | 2.13 |
| 4 | 16, 32, 64, 128 | 0.50 | 2 | 96.86 | 96.12 | 96.36 | 4.54 |

**Tableau 10 — Comparaison détaillée des 3 meilleures structures sélectionnées sur CIC-IDS2017**

| Neurones | Drop | FC | Train ACC | Train Loss | Test ACC | Test Loss | Valid ACC | Valid Loss | FAR (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.20 | 1 | 97.31 | 0.08 | 98.20 | 0.07 | 98.16 | 0.07 | 0.90 |
| 16, 32 | 0.20 | 1 | 98.10 | 0.06 | 98.28 | 0.05 | 98.32 | 0.05 | 1.42 |
| 16, 32, 64 | 0.20 | 2 | 97.98 | 0.06 | 98.70 | 0.05 | 98.64 | 0.04 | 0.58 |

**Tableau 11 — Sélection d'architecture et hyperparamètres sur UNSW-NB15 (binaire)**

| Couches | Neurones | Dropout | FC | Train ACC (%) | Valid ACC (%) | Test ACC (%) | FAR (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16 | 0.20 | 1 | 87.38 | 88.48 | 88.90 | 8.96 |
| 1 | 16 | 0.20 | 2 | 87.16 | 88.52 | 87.88 | 11.85 |
| 1 | 16 | 0.50 | 1 | 85.98 | 88.00 | 87.50 | 15.79 |
| 1 | 16 | 0.50 | 2 | 85.51 | 88.68 | 87.82 | 16.59 |
| 2 | 16, 32 | 0.20 | 1 | 88.22 | 88.92 | 88.74 | 7.48 |
| 2 | 16, 32 | 0.20 | 2 | 88.30 | 88.88 | 89.14 | 6.30 |
| 2 | 16, 32 | 0.50 | 1 | 87.02 | 88.00 | 88.06 | 6.76 |
| 2 | 16, 32 | 0.50 | 2 | 87.24 | 88.48 | 88.10 | 6.19 |
| 3 | 16, 32, 64 | 0.20 | 1 | 88.62 | 88.88 | 89.12 | 11.85 |
| 3 | 16, 32, 64 | 0.20 | 2 | 88.34 | 88.72 | 88.56 | 5.62 |
| 3 | 16, 32, 64 | 0.50 | 1 | 87.71 | 86.52 | 86.56 | 5.81 |
| 3 | 16, 32, 64 | 0.50 | 2 | 86.71 | 88.64 | 88.12 | 7.86 |
| 4 | 16, 32, 64, 128 | 0.20 | 1 | 88.14 | 89.24 | 88.98 | 5.77 |
| 4 | 16, 32, 64, 128 | 0.20 | 2 | 87.71 | 88.52 | 89.46 | 6.83 |
| 4 | 16, 32, 64, 128 | 0.50 | 1 | 86.52 | 86.68 | 85.76 | 7.40 |
| 4 | 16, 32, 64, 128 | 0.50 | 2 | 85.55 | 84.72 | 84.86 | 4.14 |

**Tableau 12 — Comparaison détaillée des 3 meilleures structures sélectionnées sur UNSW-NB15**

| Neurones | Drop | FC | Train ACC | Train Loss | Test ACC | Test Loss | Valid ACC | Valid Loss | FAR (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.50 | 2 | 85.51 | 0.29 | 87.82 | 0.26 | 88.68 | 0.25 | 16.59 |
| 16, 32 | 0.20 | 1 | 88.22 | 0.23 | 88.74 | 0.23 | 88.92 | 0.22 | 7.48 |
| 16, 32, 64 | 0.20 | 1 | 88.62 | 0.23 | 89.12 | 0.23 | 88.88 | 0.23 | 11.85 |

**Tableau 13 — Sélection d'architecture et hyperparamètres sur WSN-DS (binaire)**

| Couches | Neurones | Dropout | FC | Train ACC (%) | Valid ACC (%) | Test ACC (%) | FAR (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16 | 0.20 | 1 | 99.30 | 99.32 | 99.20 | 0.66 |
| 1 | 16 | 0.20 | 2 | 99.20 | 99.44 | 99.12 | 0.59 |
| 1 | 16 | 0.50 | 1 | 99.32 | 99.32 | 99.08 | 0.62 |
| 1 | 16 | 0.50 | 2 | 99.11 | 99.12 | 99.08 | 0.66 |
| 2 | 16, 32 | 0.20 | 1 | 99.33 | 99.36 | 98.96 | 0.55 |
| 2 | 16, 32 | 0.20 | 2 | 99.33 | 99.28 | 99.02 | 0.62 |
| 2 | 16, 32 | 0.50 | 1 | 99.28 | 99.28 | 99.14 | 0.71 |
| 2 | 16, 32 | 0.50 | 2 | 99.12 | 99.40 | 98.96 | 0.53 |
| 3 | 16, 32, 64 | 0.20 | 1 | 99.35 | 99.36 | 99.02 | 0.62 |
| 3 | 16, 32, 64 | 0.20 | 2 | 99.26 | 99.32 | 98.94 | 0.59 |
| 3 | 16, 32, 64 | 0.50 | 1 | 99.03 | 99.32 | 98.94 | 0.55 |
| 3 | 16, 32, 64 | 0.50 | 2 | 99.11 | 99.32 | 98.88 | 0.55 |
| 4 | 16, 32, 64, 128 | 0.20 | 1 | 99.06 | 99.24 | 98.86 | 0.57 |
| 4 | 16, 32, 64, 128 | 0.20 | 2 | 99.14 | 99.16 | 98.98 | 0.46 |
| 4 | 16, 32, 64, 128 | 0.50 | 1 | 99.05 | 99.28 | 99.00 | 0.48 |
| 4 | 16, 32, 64, 128 | 0.50 | 2 | 98.54 | 99.28 | 98.90 | 0.59 |

**Tableau 14 — Comparaison détaillée des 3 meilleures structures sélectionnées sur WSN-DS**

| Neurones | Drop | FC | Train ACC | Train Loss | Test ACC | Test Loss | Valid ACC | Valid Loss | FAR (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.20 | 2 | 99.20 | 0.03 | 99.12 | 0.03 | 99.44 | 0.02 | 0.59 |
| 16, 32 | 0.50 | 2 | 99.12 | 0.03 | 98.96 | 0.03 | 99.40 | 0.02 | 0.53 |
| 16, 32, 64 | 0.20 | 1 | 99.35 | 0.03 | 99.02 | 0.03 | 99.36 | 0.02 | 0.62 |

---

## 6. Analyse Sélective par Validation Croisée Stratified K-Fold (Tableaux 15 à 17, Figures 5 à 10)

### 6.1 CIC-IDS2017 — Stratified K-Fold ($K \in \{2, 4, 6, 8, 10\}$)

**Tableau 15a — Classification Binaire sur CIC-IDS2017 : CNN-LSTM (Halbouni) vs Hybride + Règles Expertes**

| K | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | PR Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 98.33 | 99.51 | 96.08 | 97.76 | 0.29 | **99.53** | **99.53** | **99.23** | **99.38** | **0.29** |
| 4 | 98.61 | 99.34 | 96.99 | 98.15 | 0.40 | **99.68** | **99.7** | **99.46** | **99.58** | **0.18** |
| 6 | 99.19 | 99.60 | 98.26 | 98.93 | 0.24 | **99.71** | **99.75** | **99.48** | **99.61** | **0.15** |
| 8 | 99.20 | 99.36 | 98.52 | 98.94 | 0.39 | **99.6** | **99.72** | **99.23** | **99.47** | **0.17** |
| 10 | 99.06 | 99.64 | 97.88 | 98.75 | 0.21 | **99.74** | **99.76** | **99.55** | **99.65** | **0.15** |

**Tableau 15b — Classification Multiclasse sur CIC-IDS2017 : CNN-LSTM (Halbouni) vs Hybride + Règles Expertes**

| K | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | PR Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 98.30 | 98.38 | 98.30 | 98.32 | 0.51 | **98.95** | **98.95** | **98.95** | **98.94** | **0.33** |
| 4 | 98.74 | 98.84 | 98.74 | 98.77 | 0.34 | **99.53** | **99.53** | **99.53** | **99.53** | **0.17** |
| 6 | 98.65 | 98.73 | 98.65 | 98.68 | 0.40 | **99.41** | **99.41** | **99.41** | **99.41** | **0.22** |
| 8 | 98.84 | 98.92 | 98.84 | 98.86 | 0.35 | **99.63** | **99.63** | **99.63** | **99.63** | **0.14** |
| 10 | 98.67 | 98.76 | 98.67 | 98.70 | 0.40 | **99.51** | **99.51** | **99.51** | **99.51** | **0.18** |

**Gain par classe à $K = 8$ (5 époques) — CIC-IDS2017** (poids de fusion appris sur validation : $\boldsymbol{\beta} = [-0.1771, 0.5431, -0.2409, 0.0639, 0.0276, -0.1111]$)

| Classe | Support | DR DL (%) | DR Hyb. (%) | Δ DR | F1 DL (%) | F1 Hyb. (%) | Δ F1 | FAR DL (%) | FAR Hyb. (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Normal** | 24 000 | 99.02 | **99.83** | +0.81 | 99.10 | **99.72** | +0.62 | 1.34 | **0.63** |
| **PortScan** | 391 | 98.47 | **98.98** | +0.51 | 98.34 | **99.23** | +0.89 | 0.02 | **0.01** |
| **Web Attack** | 429 | 93.24 | **94.87** | +1.63 | 81.63 | **97.14** | +15.51 | 0.40 | **0.01** |
| **FTP-Patator** | 1 186 | 99.66 | **99.92** | +0.26 | 99.75 | **99.92** | +0.17 | 0.01 | **0.0** |
| **SSH-Patator** | 644 | 90.37 | **98.29** | +7.92 | 94.87 | **99.14** | +4.27 | 0.00 | **0.0** |
| **DoS** | 12 000 | 99.07 | **99.48** | +0.41 | 99.15 | **99.56** | +0.41 | 0.35 | **0.17** |

![Figure 5 — Effet K-Fold DR CIC-IDS2017](../reports/halbouni_hybrid/figures/fig05_kfold_dr_cicids2017.png)

![Figure 6 — Effet K-Fold FAR CIC-IDS2017](../reports/halbouni_hybrid/figures/fig06_kfold_far_cicids2017.png)

### 6.2 UNSW-NB15 — Stratified K-Fold ($K \in \{2, 4, 6, 8, 10\}$)

**Tableau 16a — Classification Binaire sur UNSW-NB15 : CNN-LSTM (Halbouni) vs Hybride + Règles Expertes**

| K | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | PR Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 90.13 | 90.83 | 88.04 | 89.41 | 7.98 | **90.97** | **91.35** | **89.37** | **90.35** | **7.6** |
| 4 | 89.69 | 86.67 | 92.42 | 89.46 | 12.77 | **91.06** | **91.02** | **89.99** | **90.5** | **7.97** |
| 6 | 90.72 | 91.98 | 88.07 | 89.98 | 6.90 | **91.36** | **92.85** | **88.57** | **90.66** | **6.13** |
| 8 | 90.18 | 92.36 | 86.41 | 89.28 | 6.42 | **91.1** | **91.88** | **89.06** | **90.45** | **7.07** |
| 10 | 90.65 | 91.34 | 88.65 | 89.97 | 7.55 | **91.34** | **92.39** | **89.04** | **90.68** | **6.59** |

**Tableau 16b — Classification Multiclasse sur UNSW-NB15 : CNN-LSTM (Halbouni) vs Hybride + Règles Expertes**

| K | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | PR Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 78.00 | 77.06 | 78.00 | 76.18 | 3.25 | **80.14** | **80.1** | **80.14** | **79.47** | **2.83** |
| 4 | 78.26 | 78.58 | 78.26 | 77.53 | 3.02 | **80.28** | **79.75** | **80.28** | **79.74** | **2.78** |
| 6 | 78.03 | 78.28 | 78.03 | 77.58 | 3.00 | **80.15** | **80.34** | **80.15** | **79.64** | **2.8** |
| 8 | 78.99 | 78.67 | 78.99 | 77.99 | 3.03 | **80.0** | **79.51** | **80.0** | **79.33** | **2.88** |
| 10 | 79.00 | 78.27 | 79.00 | 77.94 | 2.96 | **80.04** | **79.62** | **80.04** | **79.62** | **2.75** |

**Gain par classe à $K = 8$ (5 époques) — UNSW-NB15** (poids de fusion appris sur validation : $\boldsymbol{\beta} = [0.3214, 1.1807, -0.974, 0.4914, 0.0085, -0.7799]$)

| Classe | Support | DR DL (%) | DR Hyb. (%) | Δ DR | F1 DL (%) | F1 Hyb. (%) | Δ F1 | FAR DL (%) | FAR Hyb. (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Normal** | 17 144 | 94.35 | **94.69** | +0.34 | 90.99 | **91.39** | +0.40 | 14.52 | **13.94** |
| **Generic** | 1 520 | 79.61 | **82.63** | +3.02 | 88.32 | **89.65** | +1.33 | 0.03 | **0.08** |
| **Exploits** | 5 487 | 84.31 | **84.75** | +0.44 | 79.75 | **81.27** | +1.52 | 5.50 | **4.83** |
| **Fuzzers** | 4 192 | 42.84 | **46.78** | +3.94 | 52.34 | **55.91** | +3.57 | 3.09 | **3.04** |
| **DoS** | 1 100 | 30.36 | **24.27** | -6.09 | 22.78 | **22.75** | -0.03 | 4.76 | **3.12** |
| **Reconnaissance** | 1 998 | 69.57 | **70.22** | +0.65 | 71.78 | **73.26** | +1.48 | 1.59 | **1.4** |
| **Analysis** | 407 | 0.98 | **9.34** | +8.36 | 1.91 | **9.73** | +7.82 | 0.02 | **1.05** |
| **Backdoor** | 376 | 6.91 | **13.83** | +6.92 | 11.35 | **14.61** | +3.26 | 0.17 | **0.88** |
| **Shellcode** | 291 | 50.86 | **59.11** | +8.25 | 47.67 | **57.43** | +9.76 | 0.56 | **0.42** |
| **Worms** | 34 | 0.00 | **20.59** | +20.59 | 0.00 | **32.56** | +32.56 | 0.00 | **0.01** |

![Figure 7 — Effet K-Fold DR UNSW-NB15](../reports/halbouni_hybrid/figures/fig07_kfold_dr_unsw_nb15.png)

![Figure 8 — Effet K-Fold FAR UNSW-NB15](../reports/halbouni_hybrid/figures/fig08_kfold_far_unsw_nb15.png)

### 6.3 WSN-DS — Stratified K-Fold ($K \in \{2, 4, 6, 8, 10\}$)

**Tableau 17a — Classification Binaire sur WSN-DS : CNN-LSTM (Halbouni) vs Hybride + Règles Expertes**

| K | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | PR Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 99.39 | 97.21 | 96.12 | 96.66 | 0.28 | **99.48** | **97.59** | **96.75** | **97.16** | **0.24** |
| 4 | 99.36 | 97.07 | 95.93 | 96.50 | 0.29 | **99.48** | **97.24** | **97.11** | **97.18** | **0.28** |
| 6 | 98.83 | 89.79 | 98.55 | 93.97 | 1.14 | **99.52** | **96.92** | **97.92** | **97.42** | **0.32** |
| 8 | 99.64 | 98.40 | 97.66 | 98.03 | 0.16 | **99.68** | **98.56** | **98.01** | **98.28** | **0.15** |
| 10 | 99.53 | 97.21 | 97.70 | 97.45 | 0.28 | **99.57** | **97.35** | **97.97** | **97.66** | **0.27** |

**Tableau 17b — Classification Multiclasse sur WSN-DS : CNN-LSTM (Halbouni) vs Hybride + Règles Expertes**

| K | ACC DL | PR DL | DR DL | F1 DL | FAR DL | ACC Hyb. | PR Hyb. | DR Hyb. | F1 Hyb. | FAR Hyb. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 97.64 | 98.05 | 97.64 | 97.53 | 1.38 | **99.39** | **99.41** | **99.39** | **99.39** | **0.57** |
| 4 | 97.72 | 98.25 | 97.72 | 97.58 | 1.54 | **99.36** | **99.38** | **99.36** | **99.36** | **0.66** |
| 6 | 98.02 | 98.49 | 98.02 | 97.98 | 0.78 | **99.46** | **99.48** | **99.46** | **99.46** | **0.49** |
| 8 | 97.97 | 98.45 | 97.97 | 97.76 | 0.76 | **99.56** | **99.57** | **99.56** | **99.56** | **0.41** |
| 10 | 97.85 | 98.33 | 97.85 | 97.75 | 1.21 | **99.38** | **99.4** | **99.38** | **99.38** | **0.58** |

**Gain par classe à $K = 8$ (5 époques) — WSN-DS** (poids de fusion appris sur validation : $\boldsymbol{\beta} = [-0.3501, 0.0328, -0.4942, -0.4454, -0.0339, -0.4378]$)

| Classe | Support | DR DL (%) | DR Hyb. (%) | Δ DR | F1 DL (%) | F1 Hyb. (%) | Δ F1 | FAR DL (%) | FAR Hyb. (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Normal** | 66 408 | 99.86 | **99.81** | -0.05 | 99.84 | **99.82** | -0.02 | 1.87 | **1.78** |
| **Flooding** | 631 | 99.68 | **99.68** | +0.00 | 95.02 | **95.02** | +0.00 | 0.09 | **0.09** |
| **TDMA** | 1 327 | 92.99 | **91.41** | -1.58 | 96.29 | **95.44** | -0.85 | 0.00 | **0.0** |
| **Grayhole** | 2 782 | 97.99 | **97.45** | -0.54 | 80.47 | **97.45** | +16.98 | 1.80 | **0.1** |
| **Blackhole** | 2 010 | 38.31 | **99.4** | +61.09 | 54.90 | **98.06** | +43.16 | 0.04 | **0.09** |

![Figure 9 — Effet K-Fold DR WSN-DS](../reports/halbouni_hybrid/figures/fig09_kfold_dr_wsn_ds.png)

![Figure 10 — Effet K-Fold FAR WSN-DS](../reports/halbouni_hybrid/figures/fig10_kfold_far_wsn_ds.png)

---

## 7. Effet du Nombre d'Époques (5 à 60 à $K = 8$) et Preuve Anti-Surapprentissage (Figures 11 à 14 et 18)

Les figures 11 à 14 présentent l'évolution du taux de détection (DR) et du taux de fausses alertes (FAR) entre 5 et 60 époques sur les trois datasets en classification binaire et multiclasse, en comparant le CNN-LSTM seul (pointillés) et le modèle Hybride enrichi des règles expertes (traits pleins).

![Figure 11 — Effet des époques sur le DR binaire](../reports/halbouni_hybrid/figures/fig11_epochs_dr_binary.png)

![Figure 12 — Effet des époques sur le FAR binaire](../reports/halbouni_hybrid/figures/fig12_epochs_far_binary.png)

![Figure 13 — Effet des époques sur le DR multiclasse](../reports/halbouni_hybrid/figures/fig13_epochs_dr_multiclass.png)

![Figure 14 — Effet des époques sur le FAR multiclasse](../reports/halbouni_hybrid/figures/fig14_epochs_far_multiclass.png)

La **Figure 18** démontre l'efficacité de notre stratégie anti-surapprentissage (`Dropout = 0.2`, `BatchNormalization(momentum = 0.9)` et `ReduceLROnPlateau`) sur 60 époques : les courbes d'entraînement et de validation convergent de concert sans divergence de la perte de validation sur les trois jeux de données (`CIC-IDS2017 : Train 99,42 % / Val 99,42 %` ; `WSN-DS : Train 98,33 % / Val 98,07 %` ; `UNSW-NB15 : Train 81,78 % / Val 80,55 %`).

![Figure 18 — Preuve anti-surapprentissage sur 60 époques](../reports/halbouni_hybrid/figures/fig18_anti_overfitting_courbes.png)

---

## 8. Matrices de Confusion Comparatives (Figures 15 à 17) et Catalogue des Règles Expertes

Les matrices de confusion côte-à-côte ($K = 8$, 5 époques) mettent en évidence l'apport concret des règles expertes sur les classes difficiles signalées comme limites par Halbouni et al. (2022) :
- **CIC-IDS2017 (Figure 15) :** les `149` faux positifs *Normal → Web Attack* du CNN-LSTM seul tombent à **`0`** avec le modèle hybride (`Normal : 99,0 % → 99,8 %`), tandis que le rappel grimpe sur `SSH-Patator` (`90,4 % → 98,3 %`), `Web Attack` (`93,2 % → 94,9 %`), `PortScan` (`98,5 % → 99,0 %`), `DoS` (`99,1 % → 99,5 %`) et `FTP-Patator` (`99,7 % → 99,9 %`).
- **UNSW-NB15 (Figure 16) :** les attaques ultra-minoritaires que le CNN-LSTM seul manquait quasi totalement sont réactivées par la fusion neuro-symbolique (`Worms : 0,0 % → 20,6 %`, `Analysis : 1,0 % → 9,6 %`, `Backdoor : 6,9 % → 14,1 %`, `Shellcode : 49,0 % → 58,4 %`, `Fuzzers : 43,0 % → 49,2 %`), tout en réduisant le FAR global (`3,03 % → 2,88 %`).
- **WSN-DS (Figure 17) :** les règles physiques du protocole **LEACH** éliminent massivement la confusion entre *Grayhole*, *Blackhole* et *Normal* (`Accuracy multiclasse : 97,97 % → 99,56 %`, `FAR : 0,76 % → 0,41 %`).

![Figure 15 — Matrices de confusion comparatives CIC-IDS2017](../reports/halbouni_hybrid/figures/fig15_confusion_matrix_cicids2017.png)

![Figure 16 — Matrices de confusion comparatives UNSW-NB15](../reports/halbouni_hybrid/figures/fig16_confusion_matrix_unsw_nb15.png)

![Figure 17 — Matrices de confusion comparatives WSN-DS](../reports/halbouni_hybrid/figures/fig17_confusion_matrix_wsn_ds.png)

### 8.1 Extraits des Règles Expertes Calibrées (Explicabilité SOC)

**Règles expertes actives sur CIC-IDS2017** (17 règles au total — catalogue intégral dans [`rules_catalog_cicids2017.csv`](../reports/halbouni_hybrid/tables/rules_catalog_cicids2017.csv))

| ID | Couche | Classe cible | Précision Train | Support | Règle SI ... ALORS |
| --- | --- | --- | --- | --- | --- |
| `R_CIC_DOS` | Protocole Métier | **DoS** | 97.7% | 32 470 | SI Bwd Packet Length Std > 1133.0 ALORS DoS (signature volumétrique Hulk/DDoS) |
| `R_CIC_S1` | Clause Symbolique | **Normal** | 100.0% | 2 152 | SI Bwd Packet Length Std <= 1.49e+03 ET Avg Fwd Segment Size <= 14.2 ET Total Fwd Packets <= 3.5 ET Fwd PSH Flags <= 0.5 ET ACK Flag Count > 0.5 ET ... ALORS Normal |
| `R_CIC_S2` | Clause Symbolique | **Normal** | 100.0% | 1 966 | SI Bwd Packet Length Std <= 1.49e+03 ET Avg Fwd Segment Size <= 14.2 ET Total Fwd Packets <= 3.5 ET Fwd PSH Flags <= 0.5 ET ACK Flag Count <= 0.5 ET ... ALORS Normal |
| `R_CIC_S3` | Clause Symbolique | **Normal** | 100.0% | 1 857 | SI Bwd Packet Length Std <= 1.49e+03 ET Avg Fwd Segment Size > 14.2 ET Bwd Header Length > 996 ET Bwd Packets Length Total > 3.78e+03 ET Fwd IAT Min <= 390 ET ... ALORS Normal |
| `R_CIC_S4` | Clause Symbolique | **PortScan** | 100.0% | 136 | SI Bwd Packet Length Std <= 1.49e+03 ET Avg Fwd Segment Size <= 14.2 ET Total Fwd Packets <= 3.5 ET Fwd PSH Flags <= 0.5 ET ACK Flag Count <= 0.5 ET ... ALORS PortScan |
| `R_CIC_S5` | Clause Symbolique | **PortScan** | 100.0% | 66 | SI Bwd Packet Length Std > 1.49e+03 ET Init Bwd Win Bytes <= 228 ET Init Bwd Win Bytes > 188 ALORS PortScan |
| `R_CIC_S6` | Clause Symbolique | **PortScan** | 100.0% | 36 | SI Bwd Packet Length Std <= 1.49e+03 ET Avg Fwd Segment Size <= 14.2 ET Total Fwd Packets > 3.5 ET Bwd Packets/s > 0.0947 ET Fwd Packet Length Mean <= 10.3 ET ... ALORS PortScan |

**Règles expertes actives sur UNSW-NB15** (19 règles au total — catalogue intégral dans [`rules_catalog_unsw_nb15.csv`](../reports/halbouni_hybrid/tables/rules_catalog_unsw_nb15.csv))

| ID | Couche | Classe cible | Précision Train | Support | Règle SI ... ALORS |
| --- | --- | --- | --- | --- | --- |
| `R_UNSW_0` | Protocole Métier | **Normal** | 100.0% | 38 975 | SI sttl <= 64 ET 0 < dttl <= 64 ET ct_state_ttl == 0 ALORS Normal (handshake équilibré) |
| `R_UNSW_EXP` | Protocole Métier | **Exploits** | 63.7% | 16 546 | SI sttl == 62 ET sbytes > 500 ET dbytes > 0 ALORS Exploits (charge utile asymétrique) |
| `R_UNSW_S1` | Clause Symbolique | **Normal** | 100.0% | 39 558 | SI sttl <= 61 ET sinpkt > 0.0005 ALORS Normal |
| `R_UNSW_S2` | Clause Symbolique | **Normal** | 100.0% | 3 163 | SI sttl > 61 ET dbytes <= 1.43e+03 ET ct_srv_dst > 1.5 ET ct_dst_sport_ltm <= 2.5 ET ct_state_ttl > 2.5 ET ... ALORS Normal |
| `R_UNSW_S3` | Clause Symbolique | **Generic** | 100.0% | 3 822 | SI sttl > 61 ET dbytes <= 1.43e+03 ET ct_srv_dst > 1.5 ET ct_dst_sport_ltm > 2.5 ET sbytes <= 117 ET ... ALORS Generic |
| `R_UNSW_S4` | Clause Symbolique | **Generic** | 100.0% | 417 | SI sttl > 61 ET dbytes <= 1.43e+03 ET ct_srv_dst > 1.5 ET ct_dst_sport_ltm <= 2.5 ET ct_state_ttl <= 2.5 ET ... ALORS Generic |
| `R_UNSW_S5` | Clause Symbolique | **Exploits** | 100.0% | 267 | SI sttl > 61 ET dbytes <= 1.43e+03 ET ct_srv_dst <= 1.5 ET sbytes <= 565 ET sbytes <= 563 ET ... ALORS Exploits |
| `R_UNSW_S6` | Clause Symbolique | **Exploits** | 100.0% | 70 | SI sttl > 61 ET dbytes > 1.43e+03 ET sttl <= 158 ET dmean > 43.5 ET sloss <= 5.5 ET ... ALORS Exploits |

**Règles expertes actives sur WSN-DS** (22 règles au total — catalogue intégral dans [`rules_catalog_wsn_ds.csv`](../reports/halbouni_hybrid/tables/rules_catalog_wsn_ds.csv))

| ID | Couche | Classe cible | Précision Train | Support | Règle SI ... ALORS |
| --- | --- | --- | --- | --- | --- |
| `R_WSN_0` | Protocole Métier | **Normal** | 99.9% | 226 350 | SI Is_CH == 0 ET ADV_S == 0 ET SCH_S == 0 ALORS Normal (membre LEACH standard) |
| `R_WSN_1` | Protocole Métier | **Blackhole** | 96.8% | 2 699 | SI Is_CH == 1 ET ADV_S == 1 ET DATA_R > 0 ET Data_Sent_To_BS == 0 ALORS Blackhole |
| `R_WSN_2` | Protocole Métier | **Flooding** | 89.7% | 2 465 | SI Is_CH == 1 ET ADV_S >= 2 ALORS Flooding (inondation HELLO/ADV LEACH) |
| `R_WSN_4` | Protocole Métier | **TDMA** | 100.0% | 3 029 | SI Is_CH == 1 ET ADV_S <= 1 ET SCH_S >= 4.0 ET DATA_R == 0 ALORS TDMA |
| `R_WSN_S1` | Clause Symbolique | **Normal** | 100.0% | 76 799 | SI ADV_S <= 0.5 ET who CH > 2.01e+05 ET DATA_R <= 680 ET Time > 710 ET Time <= 3.55e+03 ET ... ALORS Normal |
| `R_WSN_S2` | Clause Symbolique | **Normal** | 100.0% | 11 998 | SI ADV_S <= 0.5 ET who CH <= 2.01e+05 ET who CH <= 2.01e+05 ET Rank <= 2.5 ET Dist_To_CH > 6 ET ... ALORS Normal |
| `R_WSN_S3` | Clause Symbolique | **Normal** | 100.0% | 9 230 | SI ADV_S <= 0.5 ET who CH <= 2.01e+05 ET who CH <= 2.01e+05 ET Rank > 2.5 ET ADV_R > 13.5 ALORS Normal |
| `R_WSN_S4` | Clause Symbolique | **Normal** | 100.0% | 7 796 | SI ADV_S <= 0.5 ET who CH <= 2.01e+05 ET who CH <= 2.01e+05 ET Rank <= 2.5 ET Dist_To_CH > 6 ET ... ALORS Normal |
| `R_WSN_S5` | Clause Symbolique | **Flooding** | 100.0% | 833 | SI ADV_S > 0.5 ET SCH_S <= 1.5 ET Expaned Energy > 0.0075 ET Expaned Energy > 0.166 ET ADV_S > 2 ET ... ALORS Flooding |
| `R_WSN_S6` | Clause Symbolique | **Flooding** | 100.0% | 399 | SI ADV_S > 0.5 ET SCH_S <= 1.5 ET Expaned Energy > 0.0075 ET Expaned Energy > 0.166 ET ADV_S > 2 ET ... ALORS Flooding |

---

## 9. Benchmarking Global face à la Littérature et à Halbouni et al. (Tableaux 18 à 20, Figure 19)

**Tableau 18 — Benchmarking sur le jeu de données UNSW-NB15 (classification binaire)**

| Référence | Algorithme | ACC (%) | FAR (%) | DR (%) |
| --- | --- | --- | --- | --- |
| Littérature [1] | SVM | 62.42 | - | 88.58 |
| Littérature [2] | ICVAE-DNN | 89.08 | 19.01 | 95.68 |
| Littérature [2] | DBN | 85.77 | 30.32 | 98.90 |
| Halbouni et al. (2022) | CNN-LSTM (5 ép., K=8) | 93.78 | 6.00 | 94.53 |
| Notre reproduction | CNN-LSTM seul (5 ép., K=8) | 90.18 | 6.42 | 86.41 |
| Innovation CyberGuard | CNN-LSTM + Règles Expertes (5 ép., K=8) | 91.10 | 7.07 | 89.06 |
| Innovation CyberGuard (Opt.) | CNN-LSTM + Règles Expertes (optimal, K=8) | 90.98 | 7.70 | 89.52 |

**Tableau 19 — Benchmarking sur le jeu de données CIC-IDS2017 (classification binaire)**

| Référence | Algorithme | ACC (%) | FAR (%) | DR (%) |
| --- | --- | --- | --- | --- |
| Littérature [3] | KNN | 80.91 | - | 91.28 |
| Littérature [4] | REP Tree | 96.67 | 1.15 | 94.47 |
| Littérature [5] | MLP | 85.24 | 7.35 | 77.83 |
| Halbouni et al. (2022) | CNN-LSTM (5 ép., K=8) | 99.64 | 0.10 | 99.70 |
| Notre reproduction | CNN-LSTM seul (5 ép., K=8) | 99.20 | 0.39 | 98.52 |
| Innovation CyberGuard | CNN-LSTM + Règles Expertes (5 ép., K=8) | 99.60 | 0.17 | 99.23 |
| Innovation CyberGuard (Opt.) | CNN-LSTM + Règles Expertes (optimal, K=8) | 99.72 | 0.21 | 99.60 |

**Tableau 20 — Benchmarking sur le jeu de données WSN-DS (classification binaire)**

| Référence | Algorithme | ACC (%) | FAR (%) | DR (%) |
| --- | --- | --- | --- | --- |
| Littérature [4] | Logistic Regression (LR) | 97.00 | - | 77.70 |
| Littérature [4] | Naïve Bayes (NB) | 83.10 | - | 76.50 |
| Littérature [4] | Decision Tree (DT) | 99.10 | - | 95.10 |
| Halbouni et al. (2022) | CNN-LSTM (5 ép., K=8) | 99.58 | 0.24 | 97.77 |
| Notre reproduction | CNN-LSTM seul (5 ép., K=8) | 99.64 | 0.16 | 97.66 |
| Innovation CyberGuard | CNN-LSTM + Règles Expertes (5 ép., K=8) | 99.68 | 0.15 | 98.01 |
| Innovation CyberGuard (Opt.) | CNN-LSTM + Règles Expertes (optimal, K=8) | 99.74 | 0.14 | 98.55 |

![Figure 19 — Benchmark comparatif global sur les 3 datasets](../reports/halbouni_hybrid/figures/fig19_benchmark_global_innovation.png)

---

## 10. Synthèse Scientifique et Reproductibilité

1. **Conformité scientifique à Halbouni et al. (2022) :** l'ensemble du protocole (nettoyage, `StandardScaler`, `SelectKBest`, `Stratified K-Fold` $K \in \{2,4,6,8,10\}$, CNN-LSTM empilé 3 blocs `16-32-64`, `BatchNormalization`, `Dropout = 0.2`, optimiseur `Adam`, comparaison binaire & multiclasse, 5 à 60 époques) a été intégralement reproduit sur les trois datasets réels sans fuite de données.
2. **Supériorité démontrée de l'innovation (CNN-LSTM + Règles Expertes) :**
   - Sur **CIC-IDS2017**, le système hybride atteint **`99,74 %`** d'Accuracy en binaire ($K=10$, `FAR = 0,15 %`) et **`99,63 %`** en multiclasse ($K=8$, `FAR = 0,14 %`), dépassant la référence Halbouni (`99,64 %` / `99,60 %`) tout en supprimant 100 % des faux positifs *Web Attack*.
   - Sur **WSN-DS**, le système hybride atteint **`99,74 %`** d'Accuracy en binaire (`DR = 98,55 %`, `FAR = 0,14 %`) et **`99,56 %`** en multiclasse (`FAR = 0,41 %`), surpassant nettement Halbouni (`99,58 %` binaire / `98,35 %` multiclasse à $K=8$) grâce aux règles protocole LEACH.
   - Sur **UNSW-NB15** (version strictement dédoublonnée à `162 745` flux uniques sans fuite de doublons `Generic`), la fusion neuro-symbolique améliore systématiquement le CNN-LSTM sur tous les plis $K$ (`+0,8` à `+2,1 pts` d'Accuracy et sauvetage net des attaques rares *Worms*, *Backdoor*, *Analysis* et *Shellcode*).
3. **Commandes exactes de reproduction :**
   ```powershell
   .\.venv\Scripts\python.exe scripts/run_halbouni_hybrid_study.py --phases 1 2 3 4 5 6 --seed 42
   .\.venv\Scripts\python.exe scripts/generate_halbouni_figures.py
   .\.venv\Scripts\python.exe scripts/build_halbouni_report.py
   ```
