import os
import re
import sys
import time
import json
import glob
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.special import expit as sigmoid_sp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, label_binarize
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             roc_curve, auc, classification_report)

warnings.filterwarnings("ignore")

try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks, optimizers
    HAS_TF = True
except Exception:
    HAS_TF = False

try:
    from imblearn.over_sampling import SMOTE as _ImbSMOTE
    HAS_IMB = True
except Exception:
    HAS_IMB = False

CFG = dict(
    seed=42,
    seeds_repetitions=(42, 137, 2024),
    window=10,
    split=(0.70, 0.10, 0.20),
    batch_size=256,
    lr=1e-3,
    patience=5,
    max_epochs=60,
    dropout_cnn=(0.25, 0.5),
    dropout_lstm=0.3,
    alpha_prio_weight=0.85,
    prio_margin=0.15,
    susp_threshold=0.60,
    r0_quantile=0.1,
    smote_floor_cicids=20000,
    smote_floor_unsw=8000,
    smote_floor_rare=1000,
    benign_cap_cicids=750000,
    benign_cap_unsw=900000,
)

REF_MEMOIRE = {
    "tableau_3_3": {
        "Random Forest":     {"cicids": (96.1, 95.7, 1.80), "unsw": (89.3, 88.7, 4.60)},
        "SVM (RBF)":         {"cicids": (93.2, 92.6, 3.50), "unsw": (86.1, 85.2, 6.80)},
        "DNN (3x128)":       {"cicids": (97.0, 96.9, 1.40), "unsw": (90.6, 90.1, 3.90)},
        "CNN 1D":            {"cicids": (97.4, 97.2, 1.20), "unsw": (91.2, 90.8, 3.50)},
        "LSTM":              {"cicids": (97.8, 97.6, 1.05), "unsw": (91.9, 91.5, 3.10)},
        "CNN-LSTM":          {"cicids": (98.1, 97.9, 0.78), "unsw": (92.4, 92.0, 2.50)},
        "Hybride (propose)": {"cicids": (98.6, 98.5, 0.42), "unsw": (93.4, 93.0, 1.60)},
    },
    "tableau_3_5_ablation": {
        "Regles expertes seules":              {"cicids": (87.4, 0.28), "unsw": (84.1, 0.55)},
        "Branche DL seule (CNN-LSTM)":         {"cicids": (98.1, 0.78), "unsw": (92.4, 2.50)},
        "Fusion a poids fixe (alpha=0.5)":     {"cicids": (98.3, 0.61), "unsw": (92.8, 2.10)},
        "Fusion adaptative (hybride complet)": {"cicids": (98.6, 0.42), "unsw": (93.4, 1.60)},
    },
    "tableau_3_6_temps_cpu_ms": {"Moteur de regles": 0.02, "CNN 1D": 0.11, "LSTM": 0.38,
                                  "CNN-LSTM": 0.46, "Hybride (propose)": 0.51},
    "tableau_3_6_debit_cpu": {"Moteur de regles": 50000, "CNN 1D": 9100, "LSTM": 2600,
                               "CNN-LSTM": 2170, "Hybride (propose)": 1960},
    "auc": {"cicids": {"Hybride (propose)": 0.997, "LSTM": 0.992, "Random Forest": 0.981},
            "unsw":  {"Hybride (propose)": 0.984, "LSTM": 0.976, "Random Forest": 0.958}},
    "tpr_a_fpr_0.5pct": {"cicids": {"Hybride (propose)": 97.4, "LSTM": 95.1}},
    "reduction_far_vs_lstm_%": {"cicids": 60, "unsw": 48},
    "r0_sur_benins_test_%": {"cicids": 96.4},
    "precision_alertes_%": {"cicids": {"CNN-LSTM": 97.8, "Hybride (propose)": 99.1}},
    "alpha_median": {"Flux benins": 0.83, "Attaques couvertes par une regle": 0.66,
                     "Attaques sans regle": 0.91},
    "decomposition_reduction_far_%": {"R0 (appui symbolique)": 61,
                                       "Suppression (t=0,60)": 32,
                                       "Alpha adaptatif (+ priorite)": 7},
    "n_caracteristiques_retenues": {"cicids": 32, "unsw": 30},
    "convergence_cnn_lstm": {"cicids": {"val_acc_%": 97.2, "epoque_arret": 22},
                             "unsw": {"val_acc_%": 92.0, "epoque_arret": 18}},
}

def set_seed(seed):
    np.random.seed(seed)
    if HAS_TF:
        tf.random.set_seed(seed)

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def lstm_cell(x_t, h_prev, c_prev, W, b):

    inp = np.concatenate([x_t, h_prev])
    z = W @ inp + b
    m = h_prev.shape[0]
    f_t = _sigmoid(z[:m])
    i_t = _sigmoid(z[m:2 * m])
    c_tilde = np.tanh(z[2 * m:3 * m])
    o_t = _sigmoid(z[3 * m:])
    c_t = f_t * c_prev + i_t * c_tilde
    h_t = o_t * np.tanh(c_t)
    return h_t, c_t

def tp_lstm_exercice4(out_dir):

    np.random.seed(0)
    d, m = 3, 4
    W = np.random.randn(4 * m, d + m) * 0.1
    b = np.zeros(4 * m)
    h, c = lstm_cell(np.ones(d), np.zeros(m), np.zeros(m), W, b)
    lines = [
        "=== TP LSTM - Exercice 4 : cellule LSTM (numpy) ===",
        f"h_t : {np.round(h, 4)}",
        f"c_t : {np.round(c, 4)}",
        f"Valeurs c_t dans [-2,2] ? {bool(np.all(np.abs(c) < 2))}",
        "",
        "a) Les portes utilisent sigma (sortie dans [0,1]) car elles jouent le role de",
        "   'robinets' : 0 = bloquer, 1 = laisser passer. tanh (sortie dans [-1,1]) donnerait",
        "   des valeurs negatives qui inverseraient le signal au lieu de le moduler.",
        "b) Si f_t = 0 partout : c_t = i_t * c~_t, la memoire passee est effacee a chaque pas",
        "   -> le LSTM se reduit a un RNN simple (sans memoire longue / sans tapis roulant).",
    ]
    for dd, mm in [(128, 256)]:
        p_lstm = 4 * (mm * (dd + mm) + mm)
        p_rnn = mm * (dd + mm) + mm
        lines += [
            f"c) Parametres LSTM (d={dd}, m={mm}) = 4*m*(d+m)+4*m = {p_lstm:,}",
            f"   Parametres RNN standard         = m*(d+m)+m   = {p_rnn:,}",
            f"   Rapport LSTM/RNN = {p_lstm / p_rnn:.1f}x (4 transformations au lieu d'une).",
        ]
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(out_dir, "tp_lstm_exercice4.txt"), "w", encoding="utf-8") as f:
        f.write(txt)

    T = 100
    rng = np.random.RandomState(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    for ft, lab in [(0.99, "f_t = 0.99 (LSTM, CEC)"), (0.90, "f_t = 0.90"), (0.50, "f_t = 0.50 (RNN-like)")]:
        ax.semilogy(np.arange(T), ft ** np.arange(T), label=lab)
    ax.set_xlabel("Nombre de pas de temps")
    ax.set_ylabel(r"$\partial c_t / \partial c_{t-k}$ = $\prod f$")
    ax.set_title("Pourquoi le LSTM resout le vanishing gradient (TP, section 4.2)")
    ax.legend()
    ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_tp_gradient_highway.png"), dpi=150)
    plt.close(fig)

CICIDS_CLASSES = ["BENIGN", "DoS Hulk", "PortScan", "DDoS", "DoS GoldenEye",
                  "FTP-Patator", "SSH-Patator", "Bot"]
CICIDS_COUNTS = [2273097, 231073, 158930, 128027, 10293, 7935, 5897, 1966]
UNSW_CLASSES = ["Normal", "Exploits", "Fuzzers", "Generic", "DoS", "Reconnaissance",
                "Analysis", "Backdoors", "Shellcode", "Worms"]
UNSW_COUNTS = [2218761, 44525, 24246, 18871, 16353, 13987, 2677, 2329, 1511, 174]

CIC_KEY_COLS = ["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Total Fwd Packets",
                "Destination Port", "SYN Flag Count", "ACK Flag Count", "FIN Flag Count",
                "Packet Length Mean", "Packet Length Std", "Flow IAT Mean", "Flow IAT Std",
                "Fwd Packet Length Mean", "Init_Win_bytes_forward", "Bwd Packet Length Std",
                "Min Packet Length", "Fwd Packet Length Max"]

def load_cicids(path):
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Aucun CSV dans {path}")
    df = pd.concat([pd.read_csv(f, encoding="latin1", low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]

    dup = [c for c in df.columns if c.endswith(".1")]
    if dup:
        df = df.drop(columns=dup)

    src_col = next((c for c in ("Source IP", "Src IP", "srcip") if c in df.columns), None)
    if src_col:
        df = df.rename(columns={src_col: "src_id"})
    df = df.rename(columns={"Label": "label"})
    df["label"] = df["label"].astype(str).str.replace("\ufffd", "-", regex=False).str.strip()
    df["label"] = df["label"].replace({"DoS Hulk": "DoS Hulk", "DoS GoldenEye": "DoS GoldenEye"})
    df = df[df["label"].isin(CICIDS_CLASSES)].copy()
    return df

def load_unsw(path):
    files = sorted(glob.glob(os.path.join(path, "*training-set*.csv")) +
                   glob.glob(os.path.join(path, "*testing-set*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(path, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Aucun CSV dans {path}")
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    lab = "attack_cat" if "attack_cat" in df.columns else df.columns[-2]
    df = df.rename(columns={lab: "label"})
    df["label"] = df["label"].fillna("Normal").astype(str).str.strip().replace({"Backdoor": "Backdoors", "": "Normal"})

    if "srcip" in df.columns:
        df = df.rename(columns={"srcip": "src_id"})
    df = df.drop(columns=[c for c in ["id", "Label", "dstip", "stime", "ltime", "attack_cat"] if c in df.columns])
    df = df[df["label"].isin(UNSW_CLASSES)].copy()
    return df

def make_synthetic(dataset, n_total=36000, seed=0):

    rng = np.random.RandomState(seed)
    classes = CICIDS_CLASSES if dataset == "cicids" else UNSW_CLASSES
    counts = np.array(CICIDS_COUNTS if dataset == "cicids" else UNSW_COUNTS, dtype=float)
    w = np.log10(counts + 10) ** 2.2
    w = w / w.sum()
    n_per = np.maximum((w * n_total).astype(int), 80)
    n_per[0] = int(n_total * 0.45)

    def prof(**kw):
        base = dict(dur=12, bps=8, pps=3, fwd=2, port=443, syn=0.1, ack=0.5, fin=0.1, plm=5.5,
                    pls=5, iatm=10, iats=10, fplm=5, win=9, bpls=4, minpl=3, fpmax=6)
        base.update(kw)
        return base
    P = {
        "BENIGN":        prof(),
        "DoS Hulk":      prof(dur=11, bps=12, pps=7, fwd=6, port=80, syn=0.1, ack=0.9, plm=6.5, fplm=6, iatm=7, iats=8, bpls=7, fpmax=7.5),
        "PortScan":      prof(dur=3, bps=5, pps=8, fwd=0.7, port=-1, syn=0.95, ack=0.05, fin=0.02, plm=2, pls=1, win=6, iatm=4, fpmax=2),
        "DDoS":          prof(dur=8, bps=13.5, pps=9.5, fwd=8, port=80, syn=0.3, ack=0.8, plm=6.8, fplm=6.5, iatm=5, iats=6, fpmax=8),
        "DoS GoldenEye": prof(dur=14, bps=9, pps=4.5, fwd=4, port=80, syn=0.02, ack=0.97, fin=0.95, plm=6, iatm=11, iats=11),
        "FTP-Patator":   prof(dur=9, bps=7, pps=4, fwd=3, port=21, syn=0.1, ack=0.6, plm=4, pls=2, iatm=9, iats=2, fplm=3),
        "SSH-Patator":   prof(dur=9.6, bps=7.5, pps=4, fwd=3, port=22, syn=0.1, ack=0.6, plm=4.6, pls=2.1, iatm=9.4, iats=2.3, fplm=3.5),
        "Bot":           prof(dur=10, bps=6, pps=2, fwd=2, port=8080, syn=0.1, ack=0.5, plm=4, pls=2.5, iatm=12, iats=1.5, fplm=3.5),
    }
    if dataset == "unsw":
        keys = list(P.keys()); P2 = {}
        for i, c in enumerate(classes):
            ref = P["BENIGN" if c == "Normal" else keys[1 + (i - 1) % (len(keys) - 1)]].copy()
            if c != "Normal":
                ref["plm"] += 0.1 * i; ref["bps"] += 0.2 * (i % 3)
            P2[c] = ref
        P = P2

    def block(p, n):
        s = 0.8
        ln = lambda m, sd=s: np.exp(rng.normal(m, sd, n))
        port = (np.round(rng.uniform(1, 65000, n)) if p["port"] < 0 else
                np.round(np.clip(rng.normal(p["port"], 0.003 * p["port"] + 0.3, n), 1, 65535)))
        cols = [ln(p["dur"]), ln(p["bps"]), ln(p["pps"]), ln(p["fwd"], .6), port,
                rng.binomial(1, p["syn"], n).astype(float), rng.binomial(1, p["ack"], n).astype(float),
                rng.binomial(1, p["fin"], n).astype(float), ln(p["plm"], .5), ln(p["pls"]),
                ln(p["iatm"]), ln(p["iats"]), ln(p["fplm"], .5), ln(p["win"]), ln(p["bpls"]),
                ln(p["minpl"], .6), ln(p["fpmax"], .6)]
        return np.column_stack(cols)

    rows, labs, srcs = [], [], []

    src_pool = np.arange(max(200, n_total // 60))
    sessions = []
    for ci, c in enumerate(classes):
        left = n_per[ci]
        while left > 0:
            L = int(min(left, rng.randint(25, 150)))
            sessions.append((c, L)); left -= L
    rng.shuffle(sessions)
    for c, L in sessions:
        b = block(P[c], L)
        extra = rng.normal(0, 1, (L, 23)) + 0.15 * classes.index(c) * rng.normal(0, 1, (1, 1))
        rows.append(np.hstack([b, extra])); labs += [c] * L
        srcs += [int(rng.choice(src_pool))] * L
    cols = CIC_KEY_COLS + [f"feat_{i}" for i in range(23)]
    df = pd.DataFrame(np.vstack(rows), columns=cols)
    df["label"] = labs
    df["src_id"] = [f"src_{s}" for s in srcs]

    idx = rng.choice(len(df), 25, replace=False)
    df.loc[idx[:12], "Flow Bytes/s"] = np.nan
    df.loc[idx[12:], "Flow Packets/s"] = np.inf
    return pd.concat([df, df.sample(300, random_state=1)], ignore_index=True)

def clean(df, log):
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    n_nan = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    n1 = len(df)
    df = df.drop_duplicates()
    n2 = len(df)
    log["nettoyage"] = dict(lignes_initiales=n0, lignes_nan_inf=n_nan, doublons=n1 - n2, lignes_finales=n2)
    print(f"[Nettoyage] {n0:,} -> {n2:,} flux (NaN/inf: {n_nan}, doublons: {n1 - n2})")
    return df.reset_index(drop=True)

def encode_categoricals(df):

    cat_cols = [c for c in df.columns if df[c].dtype == object and c != "label"]
    for c in cat_cols:
        if df[c].nunique() <= 15:
            df = pd.concat([df.drop(columns=[c]), pd.get_dummies(df[c], prefix=c, dtype=float)], axis=1)
        else:
            h = np.zeros((len(df), 16))
            idx = df[c].astype(str).map(lambda s: hash(s) % 16).values
            h[np.arange(len(df)), idx] = 1.0
            df = pd.concat([df.drop(columns=[c]), pd.DataFrame(h, columns=[f"{c}_h{i}" for i in range(16)],
                                                               index=df.index)], axis=1)
    return df

def smote_simple(X, y, target_counts, k=5, seed=0):

    rng = np.random.RandomState(seed)
    Xs, ys = [X], [y]
    for cls, target in target_counts.items():
        Xc = X[y == cls]
        n_add = target - len(Xc)
        if n_add <= 0 or len(Xc) < 2:
            continue
        kk = min(k, len(Xc) - 1)
        nn = NearestNeighbors(n_neighbors=kk + 1).fit(Xc)
        neigh = nn.kneighbors(Xc, return_distance=False)[:, 1:]
        base = rng.randint(0, len(Xc), n_add)
        nb = neigh[base, rng.randint(0, kk, n_add)]
        lam = rng.rand(n_add, 1)
        Xs.append(Xc[base] + lam * (Xc[nb] - Xc[base]))
        ys.append(np.full(n_add, cls))
    return np.vstack(Xs), np.concatenate(ys)

def rebalance(X, y, class_names, dataset, seed, log, demo):

    counts = pd.Series(y).value_counts().to_dict()
    maj = max(counts, key=counts.get)
    rng = np.random.RandomState(seed)

    cap = int(0.33 * len(y)) if demo else (CFG["benign_cap_cicids"] if dataset == "cicids" else CFG["benign_cap_unsw"])
    cap = min(cap, counts[maj])
    idx_maj = np.where(y == maj)[0]
    keep = rng.choice(idx_maj, cap, replace=False)
    mask = np.ones(len(y), bool)
    mask[idx_maj] = False
    mask[keep] = True
    X, y = X[mask], y[mask]
    counts = pd.Series(y).value_counts().to_dict()
    floor = max(int(0.04 * len(y)), 200) if demo else (CFG["smote_floor_cicids"] if dataset == "cicids" else CFG["smote_floor_unsw"])
    target = {c: floor for c, n in counts.items() if n < floor}

    rare = [c for c, n in counts.items() if n < 0.0005 * len(y)]
    for c in rare:
        target[c] = max(CFG["smote_floor_rare"], counts[c] * 3) if not demo else max(counts[c] * 4, 120)
    if HAS_IMB:
        try:
            ks = max(1, min(5, min(counts.values()) - 1))
            sm = _ImbSMOTE(sampling_strategy={c: t for c, t in target.items() if t > counts[c]},
                           k_neighbors=ks, random_state=seed)
            Xr, yr = sm.fit_resample(X, y)
        except Exception:
            Xr, yr = smote_simple(X, y, target, seed=seed)
    else:
        Xr, yr = smote_simple(X, y, target, seed=seed)
    log["rebalancement"] = dict(avant=pd.Series(y).value_counts().sort_index().to_dict(),
                                apres=pd.Series(yr).value_counts().sort_index().to_dict())
    return Xr, yr

def select_features(Xtr, ytr, names, n_keep, seed, demo=False):

    n = min(len(Xtr), 20000)
    idx = np.random.RandomState(seed).choice(len(Xtr), n, replace=False)
    Xs, ys = Xtr[idx], ytr[idx]
    mi = mutual_info_classif(Xs, ys, random_state=seed)
    n_trees = 60 if demo else 300
    rf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=seed).fit(Xs, ys)
    imp = rf.feature_importances_

    imp_x = None
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(n_estimators=60 if demo else 300, max_depth=6, learning_rate=0.1,
                            tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0,
                            eval_metric="mlogloss").fit(Xs, ys)
        imp_x = xgb.feature_importances_
    except Exception:
        pass
    emb = imp / (imp.max() + 1e-12)
    if imp_x is not None:
        emb = emb + imp_x / (imp_x.max() + 1e-12)
    rfe = RFE(RandomForestClassifier(n_estimators=30, n_jobs=-1, random_state=seed),
              n_features_to_select=n_keep, step=max(1, len(names) // 8)).fit(Xs, ys)
    top = lambda s: set(np.argsort(s)[::-1][:n_keep])
    sets = [top(mi), top(emb), set(np.where(rfe.support_)[0])]
    votes = np.zeros(len(names), int)
    for s in sets:
        for i in s:
            votes[i] += 1

    order = sorted(range(len(names)), key=lambda i: (-votes[i], -imp[i]))
    chosen = [i for i in order if votes[i] >= 2][:n_keep]
    if len(chosen) < n_keep:
        chosen += [i for i in order if i not in chosen][: n_keep - len(chosen)]
    chosen = sorted(chosen)
    mi_norm = mi / (mi.max() + 1e-12)
    tbl = pd.DataFrame({"feature": names, "MI_norm": mi_norm, "RF_imp": imp,
                        "XGB_gain": (imp_x / (imp_x.max() + 1e-12)) if imp_x is not None else np.nan,
                        "votes": votes}).sort_values("MI_norm", ascending=False)
    return chosen, tbl

def make_windows(X, y, w, groups=None):

    if groups is None:
        n = len(X) - w + 1
        if n <= 0:
            raise ValueError("Pas assez de flux pour construire des fenetres")
        idx = np.arange(n)[:, None] + np.arange(w)[None, :]
        return X[idx], y[w - 1: w - 1 + n]
    groups = np.asarray(groups)
    rupt = np.where(np.r_[True, groups[1:] != groups[:-1], True])[0]
    idx_list, start = [], 0
    for end in rupt:
        if end - start >= w:
            idx_list.append(np.arange(start, end - w + 1)[:, None] + np.arange(w)[None, :])
        start = end
    if not idx_list:
        raise ValueError("Aucune sequence de source assez longue pour la fenetre")
    idx = np.vstack(idx_list)
    return X[idx], y[idx[:, -1]]

def build_cnn_lstm(w, f, C):
    inp = layers.Input((w, f))
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(inp)
    x = layers.MaxPooling1D(2, padding="same")(x)
    x = layers.Dropout(CFG["dropout_lstm"])(x)
    x = layers.LSTM(128)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(CFG["dropout_lstm"])(x)
    out = layers.Dense(C, activation="softmax")(x)
    return models.Model(inp, out, name="CNN_LSTM")

def build_lstm(w, f, C):
    inp = layers.Input((w, f))
    x = layers.LSTM(128, return_sequences=True)(inp)
    x = layers.LSTM(64)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(CFG["dropout_lstm"])(x)
    out = layers.Dense(C, activation="softmax")(x)
    return models.Model(inp, out, name="LSTM")

def build_cnn1d(w, f, C):
    inp = layers.Input((f, 1))
    x = inp
    for k in (64, 128, 64):
        x = layers.Conv1D(k, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(2, padding="same")(x)
        x = layers.Dropout(CFG["dropout_cnn"][0])(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(CFG["dropout_cnn"][1])(x)
    out = layers.Dense(C, activation="softmax")(x)
    return models.Model(inp, out, name="CNN_1D")

def build_dnn(w, f, C):
    inp = layers.Input((f,))
    x = inp
    for _ in range(3):
        x = layers.Dense(128, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
    out = layers.Dense(C, activation="softmax")(x)
    return models.Model(inp, out, name="DNN")

class DeepModel:

    def __init__(self, kind, w, f, C, epochs, seed):
        self.kind, self.w, self.f, self.C, self.epochs = kind, w, f, C, epochs
        self.history = None
        self.seed = seed
        if HAS_TF:
            build = dict(cnn_lstm=build_cnn_lstm, lstm=build_lstm, cnn1d=build_cnn1d, dnn=build_dnn)[kind]
            self.m = build(w, f, C)
            self.m.compile(optimizer=optimizers.Adam(CFG["lr"]),
                           loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        else:
            hid = dict(cnn_lstm=(128, 64), lstm=(96, 48), cnn1d=(96, 48), dnn=(128, 128, 128))[kind]
            self.m = MLPClassifier(hidden_layer_sizes=hid, batch_size=CFG["batch_size"],
                                   learning_rate_init=CFG["lr"], max_iter=1, warm_start=True,
                                   random_state=seed)

    def _shape(self, Xseq):
        if self.kind in ("cnn_lstm", "lstm"):
            return Xseq
        last = Xseq[:, -1, :]
        return last[..., None] if self.kind == "cnn1d" else last

    def fit(self, Xtr, ytr, Xva, yva):
        Xtr_, Xva_ = self._shape(Xtr), self._shape(Xva)
        if HAS_TF:
            cbs = [callbacks.EarlyStopping(patience=CFG["patience"], restore_best_weights=True,
                                           monitor="val_loss"),
                   callbacks.ReduceLROnPlateau(factor=0.5, patience=10, monitor="val_loss")]
            h = self.m.fit(Xtr_, ytr, validation_data=(Xva_, yva), epochs=self.epochs,
                           batch_size=CFG["batch_size"], callbacks=cbs, verbose=0)
            self.history = h.history
        else:
            Xtr2 = Xtr_.reshape(len(Xtr_), -1)
            Xva2 = Xva_.reshape(len(Xva_), -1)
            hist = dict(loss=[], val_loss=[], accuracy=[], val_accuracy=[])
            best, bad, best_w = 1e9, 0, None
            classes = np.arange(self.C)
            for ep in range(self.epochs):
                self.m.partial_fit(Xtr2, ytr, classes=classes) if ep == 0 else self.m.fit(Xtr2, ytr)
                ptr, pva = self.m.predict_proba(Xtr2), self.m.predict_proba(Xva2)
                ll = lambda P, y: -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)))
                hist["loss"].append(ll(ptr, ytr)); hist["val_loss"].append(ll(pva, yva))
                hist["accuracy"].append((ptr.argmax(1) == ytr).mean()); hist["val_accuracy"].append((pva.argmax(1) == yva).mean())
                if hist["val_loss"][-1] < best - 1e-4:
                    best, bad = hist["val_loss"][-1], 0
                else:
                    bad += 1
                    if bad >= CFG["patience"]:
                        break
            self.history = hist
        return self

    def predict_proba(self, Xseq):
        Xs = self._shape(Xseq)
        if HAS_TF:
            return self.m.predict(Xs, batch_size=1024, verbose=0)
        P = self.m.predict_proba(Xs.reshape(len(Xs), -1))
        out = np.zeros((len(P), self.C))
        out[:, self.m.classes_] = P
        return out

RULE_SPEC = {

    "PortScan":      ("R1", 0.90, ["Flow Duration", "Total Fwd Packets", "SYN Flag Count", "Flow Packets/s"], True),
    "DDoS":          ("R2", 0.92, ["Flow Packets/s", "Total Fwd Packets", "Flow Bytes/s", "Flow Duration"], False),

    "DoS lent":      ("R3", 0.85, ["Flow Duration", "Flow Bytes/s", "FIN Flag Count"], "exces"),
    "FTP-Patator":   ("R4", 0.88, ["Destination Port", "Flow IAT Std", "Packet Length Mean", "Packet Length Std"], False),
    "SSH-Patator":   ("R5", 0.88, ["Destination Port", "Flow IAT Std", "Packet Length Mean", "Packet Length Std"], False),
    "Bot":           ("R6", 0.82, ["Destination Port", "Flow IAT Std", "Flow Bytes/s", "Packet Length Std"], False),
    "DoS Hulk":      ("R7", 0.87, ["Flow Bytes/s", "ACK Flag Count", "Fwd Packet Length Max", "Flow IAT Mean"], False),
    "DoS GoldenEye": ("R8", 0.85, ["FIN Flag Count", "ACK Flag Count", "Flow Duration", "Flow IAT Mean"], False),

    "Reconnaissance": ("R9", 0.80, ["Flow Duration", "Total Fwd Packets", "Flow Packets/s"], False),
    "DoS":            ("R10", 0.80, ["Flow Packets/s", "Flow Bytes/s", "Total Fwd Packets"], False),
    "Exploits":       ("R11", 0.80, ["Packet Length Mean", "Flow Bytes/s", "Flow Duration"], False),
}

UNSW_ALIAS = {"Flow Duration": "dur", "Flow Packets/s": "rate", "Flow Bytes/s": "sload",
              "Total Fwd Packets": "spkts", "Packet Length Mean": "smean"}

class ExpertRuleEngine:

    def __init__(self, classes, key_names, benign_idx):
        self.classes = list(classes)
        self.cidx = {c: i for i, c in enumerate(self.classes)}
        self.key = list(key_names)
        self.f = {n: i for i, n in enumerate(self.key)}
        self.b = benign_idx
        self.rules = []

    def calibrate(self, Wtr_key, y_win, pure=None):

        pure = np.ones(len(y_win), bool) if pure is None else pure
        wm = Wtr_key.mean(1)
        gstd = wm.std(0) + 1e-12
        mb = (y_win == self.b) & pure
        self.rules = []
        for cls, (rid, wgt, cols, extra) in RULE_SPEC.items():

            if isinstance(extra, str) and extra == "exces":
                cols = [c for c in cols if c in self.f]
                if len(cols) < 2 or mb.sum() < 20:
                    continue
                j = [self.f[c] for c in cols]
                wmb = wm[mb]
                lo, hi = [], []
                for jj, c in zip(j, cols):
                    if c == "Flow Duration":
                        lo.append(np.percentile(wmb[:, jj], 98)); hi.append(np.inf)
                    elif c == "Flow Bytes/s":
                        lo.append(0.0); hi.append(np.percentile(wmb[:, jj], 2))
                    else:
                        lo.append(0.0); hi.append(0.5)
                lo, hi = np.array(lo, float), np.array(hi, float)
                conds = " ET ".join(f"{c} in [{l:.3g}, {h:.3g}]" for c, l, h in zip(cols, lo, hi))
                self.rules.append(dict(id=rid, cls=-1, cls_name=cls, w=wgt, j=j, lo=lo, hi=hi,
                                       ports=False, virtuel=True,
                                       text=f"SI {conds} ALORS {cls} : attaque hors perimetre "
                                            f"multiclasse (Tableau 2.1), evidence d'attaque "
                                            f"(confiance {wgt:.2f})"))
                continue

            if cls not in self.cidx:
                continue
            cols = [c for c in cols if c in self.f]
            m = (y_win == self.cidx[cls]) & pure
            if m.sum() < 20 or len(cols) < 2:
                continue
            j = [self.f[c] for c in cols]
            lo = np.percentile(wm[m][:, j], 5, axis=0)
            hi = np.percentile(wm[m][:, j], 95, axis=0)
            eps = 0.02 * (hi - lo) + 1e-6 * np.maximum(np.abs(hi), 1.0)
            lo, hi = lo - eps, hi + eps
            use_ports = extra and "Destination Port" in self.f
            conds = " ET ".join(f"{c} in [{l:.3g}, {h:.3g}]" for c, l, h in zip(cols, lo, hi))
            if use_ports:
                conds += " ET >= 6 ports destination distincts dans la fenetre"
            self.rules.append(dict(id=rid, cls=cls, cls_name=cls, w=wgt, j=j, lo=lo, hi=hi,
                                   ports=use_ports, virtuel=False,
                                   text=f"SI {conds} ALORS {cls} (confiance {wgt:.2f})"))

        q = CFG["r0_quantile"]
        self.r0_lo = np.percentile(wm[mb], q, axis=0)
        self.r0_hi = np.percentile(wm[mb], 100 - q, axis=0)

    def _distinct_ports(self, W):
        p = np.sort(W[:, :, self.f["Destination Port"]], axis=1)
        return 1 + (np.diff(p, axis=1) != 0).sum(1)

    def infer(self, Wkey):

        n, C = len(Wkey), len(self.classes)
        wm = Wkey.mean(1)
        R = len(self.rules)
        fired = np.zeros((n, max(R, 1)), bool)
        wts = np.zeros(max(R, 1))
        cls_of = np.zeros(max(R, 1), int)
        for k, r in enumerate(self.rules):
            ok = np.all((wm[:, r["j"]] >= r["lo"]) & (wm[:, r["j"]] <= r["hi"]), axis=1)
            if r["ports"]:
                ok &= self._distinct_ports(Wkey) >= 6
            fired[:, k] = ok
            wts[k] = r["w"]
            cls_of[k] = self.cidx.get(r["cls"], -1)
        score = np.where(fired, wts[None, :], -1.0)
        best = score.argmax(1)
        covered = score.max(1) > 0
        in_range = np.all((wm >= self.r0_lo) & (wm <= self.r0_hi), axis=1)
        r0 = (~covered) & in_range
        P = np.full((n, C), 1.0 / C)
        wgt = np.zeros(n)
        rid = np.full(n, "ABSTENTION", dtype=object)
        just = np.full(n, "Aucune regle satisfaite : decision laissee au modele profond", dtype=object)
        virt = np.zeros(n, bool)
        if covered.any():
            c_idx = cls_of[best[covered]]
            w_v = wts[best[covered]]
            blk = np.tile((1 - w_v)[:, None] / (C - 1), (1, C))
            real = c_idx >= 0
            blk[np.arange(len(c_idx))[real], c_idx[real]] = w_v[real]

            if (~real).any():
                bv = blk[~real]
                bv[:] = (w_v[~real] / (C - 1))[:, None]
                bv[:, self.b] = 1 - w_v[~real]
                blk[~real] = bv
            P[covered] = blk
            wgt[covered] = w_v
            rid[covered] = [self.rules[k]["id"] for k in best[covered]]
            just[covered] = [self.rules[k]["text"] for k in best[covered]]
            virt[covered] = c_idx < 0
        if r0.any():
            P[r0] = (1 - 0.95) / (C - 1)
            P[r0, self.b] = 0.95
            wgt[r0] = 0.95
            rid[r0] = "R0"
            just[r0] = "Flux dans les intervalles de comportement benin appris, aucune regle d'attaque satisfaite"
        cov = (covered | r0).astype(float)
        return P, cov, wgt, rid, just, virt

def norm_entropy_confidence(P):

    C = P.shape[1]
    ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(C)
    return 1.0 - ent

class AdaptiveFusion:

    def __init__(self, benign_idx, n_classes):
        self.beta = np.array([0.0, 1.0, -1.0, 0.5])
        self.b, self.C = benign_idx, n_classes

    def _g(self, Pdl, Pr, cov, virt=None):
        g1 = norm_entropy_confidence(Pdl)
        g2 = cov.astype(float)
        agree = (Pdl.argmax(1) == Pr.argmax(1))
        if virt is not None and virt.any():

            agree = np.where(virt, Pdl.argmax(1) != self.b, agree)
        g3 = agree.astype(float) * g2
        return np.column_stack([np.ones(len(Pdl)), g1, g2, g3])

    def alpha(self, Pdl, Pr, cov, virt=None):
        return sigmoid_sp(self._g(Pdl, Pr, cov, virt) @ self.beta)

    def fuse(self, Pdl, Pr, cov, alpha=None, virt=None):
        a = self.alpha(Pdl, Pr, cov, virt) if alpha is None else np.full(len(Pdl), alpha)
        S = a[:, None] * Pdl + (1 - a[:, None]) * Pr
        return S, a

    def fit(self, Pdl, Pr, cov, y, virt=None):
        from scipy.optimize import minimize
        G = self._g(Pdl, Pr, cov, virt)

        def loss(beta):
            a = sigmoid_sp(G @ beta)[:, None]
            S = a * Pdl + (1 - a) * Pr
            return -np.mean(np.log(np.clip(S[np.arange(len(y)), y], 1e-9, 1))) + 1e-3 * np.sum(beta ** 2)
        res = minimize(loss, self.beta, method="L-BFGS-B")
        self.beta = res.x
        return res

    def decide(self, Pdl, Pr, cov, wgt, alpha=None, use_rules_priority=True, use_suppression=True,
               virt=None):

        S, a = self.fuse(Pdl, Pr, cov, alpha, virt)
        pred = S.argmax(1)
        n = len(pred)
        if use_rules_priority:
            sym = Pr.argmax(1)
            cond = (cov == 1) & (wgt >= CFG["alpha_prio_weight"]) & (sym != self.b)
            if virt is not None:
                cond &= ~virt

            sc_sym = S[np.arange(n), sym]
            sc_dl = S[np.arange(n), pred]
            take = cond & (pred != sym) & (sc_dl - sc_sym <= CFG["prio_margin"])
            pred = np.where(take, sym, pred)
        status = np.where(pred == self.b, "benin", "alerte").astype(object)
        if use_suppression:
            conf = S[np.arange(n), pred]
            supp = (cov == 0) & (pred != self.b) & (conf < CFG["susp_threshold"])

            status = np.where(supp, "suspect_non_confirme", status)
            pred = np.where(supp, self.b, pred)
        return pred, S, a, status

def far_fnr(y_true, y_pred, benign_idx):

    t_att = (y_true != benign_idx)
    p_att = (y_pred != benign_idx)
    FP = int((~t_att & p_att).sum()); VN = int((~t_att & ~p_att).sum())
    FN = int((t_att & ~p_att).sum()); VP = int((t_att & p_att).sum())
    far = 100 * FP / max(FP + VN, 1)
    fnr = 100 * FN / max(FN + VP, 1)
    return far, fnr, dict(VP=VP, VN=VN, FP=FP, FN=FN)

def global_metrics(y_true, y_pred, benign_idx):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    far, fnr, cnt = far_fnr(y_true, y_pred, benign_idx)
    return dict(Accuracy=100 * acc, Precision=100 * p, Recall=100 * r, F1=100 * f1, FAR=far, FNR=fnr)

def roc_macro(y_true, P, C):
    Y = label_binarize(y_true, classes=np.arange(C))
    present = [c for c in range(C) if Y[:, c].sum() > 0]
    grid = np.linspace(0, 1, 400)
    tprs = []
    for c in present:
        fpr, tpr, _ = roc_curve(Y[:, c], P[:, c])
        tprs.append(np.interp(grid, fpr, tpr))
    mt = np.mean(tprs, 0)
    mt[0] = 0
    return grid, mt, auc(grid, mt)

def plot_confusion(y_true, y_pred, names, title, path, normalize=True):
    C = len(names)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(C))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(max(12, C * 1.7), max(5, C * 0.65)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=axes[0], cbar=False)
    axes[0].set_title("Matrice de confusion (effectifs)")
    sns.heatmap(cmn * 100, annot=True, fmt=".1f", cmap="Blues", xticklabels=names, yticklabels=names, ax=axes[1],
                vmin=0, vmax=100, cbar_kws={"label": "% de la classe reelle"})
    axes[1].set_title("Matrice de confusion normalisee par ligne (%)")
    for ax in axes:
        ax.set_xlabel("Classe predite"); ax.set_ylabel("Classe reelle")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return cm

def plot_class_distribution(counts_dict, title, path):
    s = pd.Series(counts_dict).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(s)), s.values, color=sns.color_palette("viridis", len(s)))
    ax.set_yscale("log")
    ax.set_xticks(range(len(s))); ax.set_xticklabels(s.index, rotation=40, ha="right")
    for i, v in enumerate(s.values):
        ax.text(i, v * 1.1, f"{v:,}", ha="center", fontsize=8)
    ax.set_ylabel("Nombre de flux (echelle log)"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def plot_learning_curves(hist, title, path):
    if not hist:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, len(hist["loss"]) + 1)
    ax[0].plot(ep, hist["accuracy"], label="Train"); ax[0].plot(ep, hist["val_accuracy"], label="Validation")
    ax[0].set_title("Exactitude"); ax[0].set_xlabel("Epoque"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, hist["loss"], label="Train"); ax[1].plot(ep, hist["val_loss"], label="Validation")
    ax[1].set_title("Perte (entropie croisee)"); ax[1].set_xlabel("Epoque"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.suptitle(title, fontweight="bold"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def plot_roc(curves, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (fpr, tpr, a) in curves.items():
        ax.plot(fpr, tpr, lw=2 if "Hybride" in name else 1.3, label=f"{name} (AUC = {a:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=.3)
    ins = ax.inset_axes([0.35, 0.25, 0.4, 0.4])
    for name, (fpr, tpr, a) in curves.items():
        ins.plot(fpr, tpr, lw=2 if "Hybride" in name else 1.1)
    ins.set_xlim(0, 0.05); ins.set_ylim(0.8, 1.01); ins.grid(alpha=.3); ins.set_title("zoom FPR<5%", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def plot_bars(df, cols, title, path, ylabel, ylim=None):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    df[cols].plot.bar(ax=ax, width=.8)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(alpha=.3, axis="y")
    if ylim: ax.set_ylim(*ylim)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7, padding=1)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def run_once(args):

    t_start = time.time()
    out = args.out
    os.makedirs(out, exist_ok=True)
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)
    set_seed(CFG["seed"])
    log = {"tensorflow": HAS_TF, "imblearn": HAS_IMB, "demo": bool(args.demo), "dataset": args.dataset,
           "germe": int(CFG["seed"]), "epochs": int(args.epochs), "fenetre": CFG["window"],
           "n_demo": int(args.n_demo)}
    if not HAS_TF:
        print("[!] TensorFlow absent : modeles de secours sklearn (test du pipeline uniquement).")

    tp_lstm_exercice4(out)

    if args.demo or not args.data_path:
        df = make_synthetic(args.dataset, n_total=args.n_demo, seed=CFG["seed"])
        args.demo = True
        print(f"[Demo] jeu synthetique : {len(df):,} flux")
    else:
        df = load_cicids(args.data_path) if args.dataset == "cicids" else load_unsw(args.data_path)
        print(f"[Donnees] {args.dataset} : {len(df):,} flux")
    classes = CICIDS_CLASSES if args.dataset == "cicids" else UNSW_CLASSES
    benign_name = classes[0]

    plot_class_distribution(df["label"].value_counts().to_dict(),
                            f"Distribution des classes - {args.dataset.upper()} (avant reequilibrage)",
                            os.path.join(figdir, "fig3_1_distribution_classes.png"))

    df = clean(df, log)
    le = LabelEncoder().fit(classes)
    y_all = le.transform(df["label"].values)

    groups_all = df["src_id"].astype(str).values if "src_id" in df.columns else None
    X_df = df.drop(columns=["label"] + (["src_id"] if groups_all is not None else []))
    X_df = encode_categoricals(X_df)
    feat_all = list(X_df.columns)
    X_raw = X_df.values.astype(np.float64)
    C = len(classes)
    benign_idx = int(le.transform([benign_name])[0])

    idx = np.arange(len(y_all))
    i_tr, i_tmp = train_test_split(idx, test_size=0.30, stratify=y_all, random_state=CFG["seed"])
    i_va, i_te = train_test_split(i_tmp, test_size=2 / 3, stratify=y_all[i_tmp], random_state=CFG["seed"])

    i_tr, i_va, i_te = np.sort(i_tr), np.sort(i_va), np.sort(i_te)
    print(f"[Partition] train={len(i_tr):,} val={len(i_va):,} test={len(i_te):,}")

    scaler = MinMaxScaler().fit(X_raw[i_tr])
    X_s = scaler.transform(X_raw)

    n_keep = min(32 if args.dataset == "cicids" else 30, X_s.shape[1])
    t0 = time.time()
    chosen, fs_table = select_features(X_s[i_tr], y_all[i_tr], feat_all, n_keep, CFG["seed"], args.demo)
    print(f"[Selection] {len(chosen)}/{len(feat_all)} caracteristiques retenues ({time.time() - t0:.0f}s)")
    fs_table.to_csv(os.path.join(out, "tableau_2_3_selection_caracteristiques.csv"), index=False)
    log["features_retenues"] = [feat_all[i] for i in chosen]
    top15 = fs_table.head(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top15["feature"][::-1], top15["MI_norm"][::-1], color="steelblue")
    ax.set_xlabel("Information mutuelle normalisee"); ax.set_title("15 premieres caracteristiques (Tableau 2.3)")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_selection_caracteristiques.png"), dpi=150); plt.close(fig)

    Xtr_bal, ytr_bal = rebalance(X_s[i_tr][:, chosen], y_all[i_tr], classes, args.dataset, CFG["seed"], log, args.demo)
    print(f"[SMOTE] train {len(i_tr):,} -> {len(ytr_bal):,}")
    plot_class_distribution({classes[c]: int(n) for c, n in pd.Series(ytr_bal).value_counts().items()},
                            "Distribution des classes du train apres rebalancement", os.path.join(figdir, "fig_distribution_apres_smote.png"))

    W = CFG["window"]
    g_tr = groups_all[i_tr] if groups_all is not None else None
    g_va = groups_all[i_va] if groups_all is not None else None
    g_te = groups_all[i_te] if groups_all is not None else None

    Wtr, ytr = make_windows(Xtr_bal, ytr_bal, W, None)
    Wva, yva = make_windows(X_s[i_va][:, chosen], y_all[i_va], W, g_va)
    Wte, yte = make_windows(X_s[i_te][:, chosen], y_all[i_te], W, g_te)

    if args.dataset == "cicids" or args.demo:
        key_pairs = [(c, c) for c in CIC_KEY_COLS if c in feat_all]
    else:
        key_pairs = [(k, v) for k, v in UNSW_ALIAS.items() if v in feat_all]
    key_names = [k for k, _ in key_pairs]
    key_idx = [feat_all.index(v) for _, v in key_pairs]
    Wtr_key, ytr_key = make_windows(X_raw[i_tr][:, key_idx].astype(np.float32), y_all[i_tr], W, g_tr)
    Wva_key, _ = make_windows(X_raw[i_va][:, key_idx].astype(np.float32), y_all[i_va], W, g_va)
    Wte_key, _ = make_windows(X_raw[i_te][:, key_idx].astype(np.float32), y_all[i_te], W, g_te)
    if groups_all is None:
        print("[!] Aucune colonne source disponible : fenetres consecutives simples "
              "(les CSV MachineLearningCVE ne contiennent pas d'adresse IP source).")
    F = len(chosen)

    epochs = args.epochs
    deep = {}
    temps_train = {}
    for key, label in [("lstm", "LSTM"), ("cnn1d", "CNN 1D"), ("dnn", "DNN (3x128)"), ("cnn_lstm", "CNN-LSTM")]:
        t0 = time.time()
        print(f"[T1] entrainement {label} ...")
        deep[label] = DeepModel(key, W, F, C, epochs, CFG["seed"]).fit(Wtr, ytr, Wva, yva)
        temps_train[label] = round(time.time() - t0, 1)
        print(f"     {label} termine en {temps_train[label]:.0f}s ({len(deep[label].history['loss'])} epoques)")
    log["temps_entrainement_s"] = temps_train
    log["epoques_effectives"] = {k: len(m.history["loss"]) for k, m in deep.items()}
    plot_learning_curves(deep["CNN-LSTM"].history, f"Courbes d'apprentissage CNN-LSTM - {args.dataset.upper()}",
                         os.path.join(figdir, "fig3_2_courbes_apprentissage_cnn_lstm.png"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, m in deep.items():
        ax[0].plot(m.history["val_accuracy"], label=k); ax[1].plot(m.history["val_loss"], label=k)
    ax[0].set_title("Exactitude de validation"); ax[1].set_title("Perte de validation")
    for a_ in ax: a_.set_xlabel("Epoque"); a_.legend(fontsize=8); a_.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_convergence_tous_modeles.png"), dpi=150); plt.close(fig)

    Xtr_flat = Xtr_bal
    n_rf = 100 if args.demo else 300
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=n_rf, min_samples_leaf=2, n_jobs=-1, random_state=CFG["seed"]).fit(Xtr_flat, ytr_bal)
    n_svm = min(len(Xtr_flat), 3000 if args.demo else 300000)
    isv = np.random.RandomState(CFG["seed"]).choice(len(Xtr_flat), n_svm, replace=False)
    svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, decision_function_shape="ovr",
              random_state=CFG["seed"]).fit(Xtr_flat[isv], ytr_bal[isv])
    print(f"[T1] RF + SVM entraines en {time.time() - t0:.0f}s")

    Xte_flat = Wte[:, -1, :]
    Xva_flat = Wva[:, -1, :]
    probs_te, probs_va, tinf = {}, {}, {}
    for k, m in deep.items():
        t0 = time.time(); probs_te[k] = m.predict_proba(Wte); tinf[k] = 1000 * (time.time() - t0) / len(Wte)
        probs_va[k] = m.predict_proba(Wva)
    def full_proba(model, X):
        P = np.zeros((len(X), C)); P[:, model.classes_] = model.predict_proba(X); return P
    t0 = time.time(); probs_te["Random Forest"] = full_proba(rf, Xte_flat); tinf["Random Forest"] = 1000 * (time.time() - t0) / len(Xte_flat)
    t0 = time.time(); probs_te["SVM (RBF)"] = full_proba(svm, Xte_flat); tinf["SVM (RBF)"] = 1000 * (time.time() - t0) / len(Xte_flat)
    probs_va["Random Forest"] = full_proba(rf, Xva_flat)

    names_enc = list(le.classes_)
    engine = ExpertRuleEngine(names_enc, key_names, benign_idx)
    _ix = np.arange(len(ytr_key))[:, None] + np.arange(W)[None, :]
    _yl = y_all[i_tr][_ix]
    pure_tr = (_yl == _yl[:, [-1]]).all(1)
    engine.calibrate(Wtr_key, ytr_key, pure_tr)
    print(f"[T3] {len(engine.rules)} regles d'attaque + R0 calibrees sur le train ({', '.join(r['id'] for r in engine.rules)})")
    log["regles"] = [r["id"] for r in engine.rules]
    log["regles_attaque_R1_R8"] = sorted([r["id"] for r in engine.rules if re.fullmatch(r"R[1-8]", r["id"])])
    with open(os.path.join(out, "base_de_regles.txt"), "w", encoding="utf-8") as fh:
        for r in engine.rules:
            fh.write(f"{r['id']} [{r.get('cls_name', r['cls'])}] poids={r['w']}\n   {r['text']}\n")
    t0 = time.time()
    Pr_va, cov_va, w_va, _, _, virt_va = engine.infer(Wva_key)
    Pr_te, cov_te, w_te, rid_te, just_te, virt_te = engine.infer(Wte_key)
    tinf["Moteur de regles"] = 1000 * (time.time() - t0) / (len(Wva_key) + len(Wte_key))

    rules_pred = np.where(cov_te == 1, Pr_te.argmax(1), benign_idx)
    log["regles_couverture_test_%"] = float(100 * cov_te.mean())
    log["regles_declenchees"] = {k: int(v) for k, v in pd.Series(rid_te).value_counts().items()}
    print(f"[T3] Couverture test = {100 * cov_te.mean():.1f} %  declenchements = {log['regles_declenchees']}")

    Pdl_va, Pdl_te = probs_va["CNN-LSTM"], probs_te["CNN-LSTM"]
    fusion = AdaptiveFusion(benign_idx, C)
    res = fusion.fit(Pdl_va, Pr_va, cov_va, yva, virt_va)
    print(f"[T4] beta appris = {np.round(fusion.beta, 3)}  (perte validation {res.fun:.4f})")
    log["beta"] = [float(b) for b in fusion.beta]
    t0 = time.time()
    pred_h, S_te, alpha_te, status_te = fusion.decide(Pdl_te, Pr_te, cov_te, w_te, virt=virt_te)
    t_fus = 1000 * (time.time() - t0) / len(Pdl_te)

    mask_r3 = virt_te & (pred_h == benign_idx)
    n_r3 = int(mask_r3.sum())
    status_te = np.where(mask_r3, "suspect_non_confirme", status_te)
    if n_r3:
        print(f"[T4] R3 (DoS lent, hors perimetre multiclasse) : {n_r3} fenetres en « suspect non confirme »")
    probs_te["Hybride (propose)"] = S_te
    tinf["Hybride (propose)"] = tinf["CNN-LSTM"] + tinf["Moteur de regles"] + t_fus

    preds = {k: P.argmax(1) for k, P in probs_te.items() if k != "Hybride (propose)"}
    preds["Hybride (propose)"] = pred_h
    order = ["Random Forest", "SVM (RBF)", "DNN (3x128)", "CNN 1D", "LSTM", "CNN-LSTM", "Hybride (propose)"]
    rows = {}
    for k in order:
        m = global_metrics(yte, preds[k], benign_idx)
        rows[k] = m
    tab33 = pd.DataFrame(rows).T
    tab33.to_csv(os.path.join(out, "tableau_3_3_comparaison_modeles.csv"))
    print("\n=== Tableau 3.3 : comparaison globale (test) ===")
    print(tab33.round(2).to_string())

    def _attack_prec(y, p):
        att, ptt = (y != benign_idx), (p != benign_idx)
        return float(100 * (att & ptt).sum() / max(ptt.sum(), 1))
    log["precision_alertes_%"] = {"CNN-LSTM": round(_attack_prec(yte, Pdl_te.argmax(1)), 2),
                                   "Hybride (propose)": round(_attack_prec(yte, pred_h), 2)}
    log["r0_sur_benins_test_%"] = round(float(100 * (rid_te[yte == benign_idx] == "R0").mean()), 2)
    far_lstm = float(tab33.loc["LSTM", "FAR"])
    far_hyb = float(tab33.loc["Hybride (propose)", "FAR"])

    log["reduction_far_vs_lstm_%"] = round(100 * (far_lstm - far_hyb) / max(far_lstm, 1e-9), 1)

    best_single = float(tab33.loc[order[:-1], "FAR"].min())
    log["reduction_far_vs_meilleur_iso_%"] = round(100 * (best_single - far_hyb) / max(best_single, 1e-9), 1)

    names_enc = list(le.classes_)
    rep = classification_report(yte, pred_h, labels=np.arange(C), target_names=names_enc,
                                output_dict=True, zero_division=0)
    tabcl = pd.DataFrame({k: {"Support": v["support"], "Precision (%)": 100 * v["precision"],
                              "Rappel (%)": 100 * v["recall"], "F1 (%)": 100 * v["f1-score"]}
                          for k, v in rep.items() if k in names_enc}).T
    tabcl.to_csv(os.path.join(out, "tableau_3_1_par_classe_hybride.csv"))
    print("\n=== Tableau 3.1/3.2 : performances par classe (Hybride) ===")
    print(tabcl.round(2).to_string())

    cms = {}
    for k in order:
        safe = re.sub(r"[^A-Za-z0-9]+", "_", k).strip("_").lower()
        cms[k] = plot_confusion(yte, preds[k], names_enc, f"Matrice de confusion - {k} - {args.dataset.upper()}",
                                os.path.join(figdir, f"fig3_3_confusion_{safe}.png"))

    curves, aucs = {}, {}
    for k in ["Random Forest", "LSTM", "CNN-LSTM", "Hybride (propose)"]:
        fpr, tpr, a = roc_macro(yte, probs_te[k], C)
        curves[k] = (fpr, tpr, a); aucs[k] = a
    plot_roc(curves, f"Courbes ROC moyennees - {args.dataset.upper()}", os.path.join(figdir, "fig3_4_roc.png"))
    log["auc"] = {k: float(v) for k, v in aucs.items()}

    log["tpr_at_0.5pct_fpr"] = {k: round(float(np.interp(0.005, curves[k][0], curves[k][1])), 4)
                                 for k in curves}

    plot_bars(tab33.loc[order], ["Accuracy", "F1"], f"Exactitude et F1-score - {args.dataset.upper()}",
              os.path.join(figdir, "fig3_5_accuracy_f1.png"), "%", ylim=(max(0, tab33[["Accuracy", "F1"]].values.min() - 5), 100.5))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(order, tab33.loc[order, "FAR"], color=["#999"] * 6 + ["#d62728"])
    ax.bar_label(bars, fmt="%.2f%%", fontsize=8)
    ax.set_ylabel("FAR (%)"); ax.set_title(f"Taux de fausses alertes (FAR) - {args.dataset.upper()}")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right"); ax.grid(alpha=.3, axis="y")

    red_lstm = 100 * (far_lstm - far_hyb) / max(far_lstm, 1e-9)
    ax.text(0.98, 0.95, f"Reduction vs LSTM seul (convention du memoire) : {red_lstm:.0f} %",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig3_6_far.png"), dpi=150); plt.close(fig)
    log["reduction_far_relative_%"] = float(red_lstm)

    abl = {}
    abl["Regles expertes seules"] = rules_pred
    abl["Branche DL seule (CNN-LSTM)"] = Pdl_te.argmax(1)
    abl["Fusion a poids fixe (alpha=0.5)"] = fusion.decide(Pdl_te, Pr_te, cov_te, w_te, alpha=0.5, use_rules_priority=False, use_suppression=False, virt=virt_te)[0]
    abl["Fusion adaptative (hybride complet)"] = pred_h
    abl["(complement) Fusion adaptative sans arbitrage"] = fusion.decide(Pdl_te, Pr_te, cov_te, w_te, use_rules_priority=False, use_suppression=False, virt=virt_te)[0]
    abl_tab = pd.DataFrame({k: global_metrics(yte, p, benign_idx) for k, p in abl.items()}).T
    abl_tab.to_csv(os.path.join(out, "tableau_3_5_ablation.csv"))
    print("\n=== Tableau 3.5 : etude d'ablation ===")
    print(abl_tab.round(2).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    abl_tab[["Accuracy", "F1"]].plot.bar(ax=ax[0]); ax[0].set_title("Ablation : Exactitude / F1 (%)")
    abl_tab[["FAR", "FNR"]].plot.bar(ax=ax[1], color=["#d62728", "#ff7f0e"]); ax[1].set_title("Ablation : FAR / FNR (%)")
    for a_ in ax:
        plt.setp(a_.get_xticklabels(), rotation=25, ha="right", fontsize=8); a_.grid(alpha=.3, axis="y")
        for c in a_.containers: a_.bar_label(c, fmt="%.1f", fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig3_7_ablation.png"), dpi=150); plt.close(fig)

    far_base = float(tab33.loc["CNN-LSTM", "FAR"])
    red_tot = max(far_base - far_hyb, 1e-9)

    pred_ns = fusion.decide(Pdl_te, Pr_te, cov_te, w_te, use_suppression=False, virt=virt_te)[0]
    far_ns = far_fnr(yte, pred_ns, benign_idx)[0]
    part_supp = float(np.clip(100 * (far_ns - far_hyb) / red_tot, 0, 100))

    Pr_nor0 = Pr_te.copy(); cov_nor0 = cov_te.copy()
    m0 = rid_te == "R0"
    Pr_nor0[m0] = 1.0 / C; cov_nor0[m0] = 0.0
    pred_nor0 = fusion.decide(Pdl_te, Pr_nor0, cov_nor0, w_te, use_suppression=False, virt=virt_te)[0]
    far_nor0 = far_fnr(yte, pred_nor0, benign_idx)[0]
    part_r0 = float(np.clip(100 * (far_nor0 - far_hyb) / red_tot, 0, 100))
    part_alpha = max(0.0, 100 - part_supp - part_r0)
    log["decomposition_reduction_far_%"] = {"R0 (appui symbolique)": round(part_r0, 1),
                                             "Suppression (t=0,60)": round(part_supp, 1),
                                             "Alpha adaptatif (+ priorite)": round(part_alpha, 1)}
    print(f"[T5] Decomposition de la reduction du FAR (memoire : 61/32/7) : "
          f"R0={part_r0:.0f} %, suppression={part_supp:.0f} %, alpha={part_alpha:.0f} %")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    groups = {"Flux benins": (yte == benign_idx),
              "Attaques couvertes par une regle": (yte != benign_idx) & (cov_te == 1),
              "Attaques sans regle": (yte != benign_idx) & (cov_te == 0)}
    alpha_med = {}
    for gname, mk in groups.items():
        if mk.sum() > 5:
            ax.hist(alpha_te[mk], bins=30, alpha=.55, density=True, label=f"{gname} (med={np.median(alpha_te[mk]):.2f})")
            alpha_med[gname] = float(np.median(alpha_te[mk]))
    ax.set_xlabel(r"$\alpha$ (poids de la branche profonde)"); ax.set_ylabel("Densite")
    ax.set_title("Distribution empirique du poids adaptatif alpha"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_distribution_alpha.png"), dpi=150); plt.close(fig)
    log["alpha_median"] = alpha_med

    st = pd.Series(status_te).value_counts().to_dict()
    log["statuts_decision"] = {k: int(v) for k, v in st.items()}
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie(list(st.values()), labels=list(st.keys()), autopct="%1.1f%%", startangle=90, colors=sns.color_palette("Set2"))
    ax.set_title("Statut des decisions du systeme hybride (test)")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_statuts_alertes.png"), dpi=150); plt.close(fig)

    ex_idx = np.where((pred_h != benign_idx))[0][:12]
    alerts = []
    for i in ex_idx:
        alerts.append(dict(classe_predite=names_enc[pred_h[i]], classe_reelle=names_enc[yte[i]],
                           score_fusion=round(float(S_te[i, pred_h[i]]), 4), alpha=round(float(alpha_te[i]), 3),
                           regle=str(rid_te[i]), justification=str(just_te[i]), statut=str(status_te[i])))
    pd.DataFrame(alerts).to_csv(os.path.join(out, "exemples_alertes_explicables.csv"), index=False, encoding="utf-8-sig")

    lat_all = pd.DataFrame({"Temps (ms/flux)": {k: v for k, v in tinf.items()}})
    lat_all["Debit (flux/s)"] = 1000.0 / lat_all["Temps (ms/flux)"].clip(lower=1e-6)
    lat_all.to_csv(os.path.join(out, "tableau_3_6_tous_composants.csv"))

    ordre36 = ["Moteur de regles", "CNN 1D", "LSTM", "CNN-LSTM", "Hybride (propose)"]
    lat = lat_all.loc[[k for k in ordre36 if k in lat_all.index]]
    lat.to_csv(os.path.join(out, "tableau_3_6_temps_inference.csv"))
    print("\n=== Tableau 3.6 : temps d'inference (composantes du memoire) ===")
    print(lat.round(4).to_string())
    log["temps_inference_ms"] = {k: float(v) for k, v in lat_all["Temps (ms/flux)"].items()}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lat["Temps (ms/flux)"].plot.barh(ax=ax, color="teal"); ax.set_xlabel("ms / flux (CPU)")
    ax.set_title("Temps d'inference par flux"); ax.grid(alpha=.3, axis="x"); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_temps_inference.png"), dpi=150); plt.close(fig)

    if args.window_study:
        ws = {}
        for w in (5, 10, 20):
            a_tr, b_tr = make_windows(Xtr_bal, ytr_bal, w); a_va, b_va = make_windows(X_s[i_va][:, chosen], y_all[i_va], w)
            m = DeepModel("cnn_lstm", w, F, C, max(5, epochs // 2), CFG["seed"]).fit(a_tr, b_tr, a_va, b_va)
            ws[w] = 100 * accuracy_score(b_va, m.predict_proba(a_va).argmax(1))
        log["fenetre_vs_accuracy_val"] = ws
        fig, ax = plt.subplots(figsize=(5, 3.5)); ax.plot(list(ws), list(ws.values()), "o-")
        ax.set_xlabel("Fenetre (flux)"); ax.set_ylabel("Accuracy validation (%)"); ax.grid(alpha=.3)
        ax.set_title("Calibration de la fenetre temporelle"); fig.tight_layout()
        fig.savefig(os.path.join(figdir, "fig_fenetre_temporelle.png"), dpi=150); plt.close(fig)

    log["metriques_globales"] = {k: {m: float(v) for m, v in d.items()} for k, d in rows.items()}
    log["duree_totale_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(out, "resume_resultats.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[OK] Resultats ecrits dans : {os.path.abspath(out)}")
    print(f"     Hybride : Acc={tab33.loc['Hybride (propose)', 'Accuracy']:.2f} %  "
          f"F1={tab33.loc['Hybride (propose)', 'F1']:.2f} %  FAR={tab33.loc['Hybride (propose)', 'FAR']:.2f} %  "
          f"AUC={aucs['Hybride (propose)']:.4f}")
    return dict(tab33=tab33, abl_tab=abl_tab, log=log, lat=lat_all)

def concordance_memoire(log, tab33, abl_tab, lat, out, reps=1):

    ds = log.get("dataset", "cicids")
    demo = bool(log.get("demo"))
    note_demo = "jeu synthetique --demo : ecart ATTENDU, valeurs de reference valables sur donnees reelles" if demo else ""
    rows = []

    def add(section, grandeur, val_mem, val_ob, note=""):
        try:
            ecart = round(float(val_ob) - float(val_mem), 4) if (val_mem is not None and val_ob is not None) else None
        except (TypeError, ValueError):
            ecart = None
        rows.append(dict(reference=section, grandeur=grandeur, valeur_memoire=val_mem,
                         valeur_obtenue=val_ob, ecart=ecart,
                         note="; ".join(x for x in (note, note_demo) if x)))

    design = [
        ("Tab. 2.4/Annexe D", "Fenetre (flux consecutifs d'une meme source)", "10", CFG["window"], ""),
        ("Tab. 2.4", "CNN-LSTM", "Conv1D 64 (k=3) + MaxPool + LSTM 128 + dense 64, dropout 0,3",
         "Conv1D(64,3)+MaxPool+Dropout(0.3)+LSTM(128)+Dense(64)+Dropout(0.3)+softmax", ""),
        ("Tab. 2.4", "LSTM", "2 couches LSTM (128, 64) + dense 64, dropout 0,3",
         "LSTM(128,return_seq)+LSTM(64)+Dense(64)+Dropout(0.3)", ""),
        ("Tab. 2.4", "CNN 1D", "Conv1D 64/128/64 (k=3) + MaxPool + dense 128, dropout 0,25/0,5",
         "idem (build_cnn1d)", ""),
        ("Tab. 2.4", "DNN (ref.)", "3 couches denses 128 + BN, dropout 0,4", "idem (build_dnn)", ""),
        ("Tab. 2.4", "Random Forest (ref.)", "300 arbres, Gini, min_samples_leaf=2",
         f"300 arbres (60 en demo), min_samples_leaf=2", ""),
        ("Tab. 2.4", "SVM (ref.)", "RBF, C=10, gamma=scale, 300 000 flux",
         "C=10, gamma=scale (3 000 en demo)", ""),
        ("Annexe D", "Epoques max / patience", "60 / 5", f"{log.get('epochs')}/{CFG['patience']}", ""),
        ("Annexe D", "Optimiseur", "Adam lr 0,001, lot 256, decroissance /2 toutes les 10 ep.",
         f"lr={CFG['lr']}, lot={CFG['batch_size']}, ReduceLROnPlateau(0.5, pat. 10)", ""),
        ("Annexe D", "Germes des repetitions", "42, 137, 2024", str(list(CFG["seeds_repetitions"])),
         f"{reps} repetition(s) executee(s) ici"),
        ("Tab. 2.5", "Base de regles d'attaque", "R1-R8 (8 regles)", ", ".join(log.get("regles", [])),
         "R9-R11 = generalisations UNSW ; R3 = evidence d'attaque (classes lentes hors perimetre, Tab. 2.1)"),
        ("Tab. 2.5", "Regle de normalite R0", "intervalles benins p0,1-p99,9, poids 0,95",
         f"p{CFG['r0_quantile']}-p{100 - CFG['r0_quantile']}, poids 0,95", ""),
        ("Sec. 2.6.2", "Fusion", "S = alpha*p_DL + (1-alpha)*p_regles, alpha = sigmoid(beta.g)",
         "idem (AdaptiveFusion, eq. 2.10-2.11)", ""),
        ("Sec. 2.6.3", "Priorite symbolique", "poids >= 0,85 et marge 15 pts",
         f"{CFG['alpha_prio_weight']} / {CFG['prio_margin']}", ""),
        ("Sec. 2.6.3", "Suppression des fausses alertes", "t = 0,60", CFG["susp_threshold"], ""),
        ("Sec. 2.3.4", "Sous-echantillonnage majoritaire", "BENIGN -> 750 000 ; Normal -> 900 000",
         f"{CFG['benign_cap_cicids']} / {CFG['benign_cap_unsw']} (plafond proportionnel en demo)", ""),
        ("Sec. 2.3.4", "Planchers SMOTE", "20 000 (CICIDS) ; 8 000 (UNSW) ; Worms -> 1 000",
         f"{CFG['smote_floor_cicids']} / {CFG['smote_floor_unsw']} / {CFG['smote_floor_rare']}", ""),
        ("Sec. 2.3.5", "Selection de caracteristiques", "consensus IM + (RF et XGBoost) + RFE, >= 2/3",
         f"{len(log.get('features_retenues', []))} retenues (memoire : {REF_MEMOIRE['n_caracteristiques_retenues'].get(ds)})", ""),
        ("Sec. 2.9.1", "Partition", "70/10/20 stratifiee, test utilise une seule fois",
         str(CFG["split"]), ""),
        ("Sec. 2.8", "Metriques", "Accuracy, Precision, Recall, F1, FAR (2.16), FNR (2.17), ROC/AUC",
         "idem (global_metrics, far_fnr, roc_macro)", ""),
        ("Sec. 2.4.4", "Recherche d'hyperparametres", "40 configurations, CV 5 plis",
         "non rejouee : hyperparametres FINAUX du Tableau 2.4 codes en dur", "choix d'implementation documente"),
    ]
    for section, grandeur, vm, vc, note in design:
        rows.append(dict(reference=section, grandeur=grandeur, valeur_memoire=vm,
                         valeur_obtenue=vc, ecart=None,
                         note="; ".join(x for x in (note, note_demo) if x)))

    tabref = REF_MEMOIRE["tableau_3_3"].get(ds, {})
    for k, (a, f1, far) in tabref.items():
        if k in tab33.index:
            add(f"Tab. 3.3 [{ds.upper()}]", f"{k} - Accuracy (%)", a, round(float(tab33.loc[k, "Accuracy"]), 2))
            add(f"Tab. 3.3 [{ds.upper()}]", f"{k} - F1 (%)", f1, round(float(tab33.loc[k, "F1"]), 2))
            add(f"Tab. 3.3 [{ds.upper()}]", f"{k} - FAR (%)", far, round(float(tab33.loc[k, "FAR"]), 2))
    ablref = REF_MEMOIRE["tableau_3_5_ablation"]
    for k, (a, far) in ablref.items():
        if k in abl_tab.index:
            add(f"Tab. 3.5 [{ds.upper()}]", f"{k} - Accuracy (%)", a, round(float(abl_tab.loc[k, "Accuracy"]), 2))
            add(f"Tab. 3.5 [{ds.upper()}]", f"{k} - FAR (%)", far, round(float(abl_tab.loc[k, "FAR"]), 2))
    latref = REF_MEMOIRE["tableau_3_6_temps_cpu_ms"]
    for k, v in latref.items():
        if lat is not None and k in lat.index:
            add(f"Tab. 3.6 [{ds.upper()}]", f"{k} - temps CPU (ms/flux)", v,
                round(float(lat.loc[k, "Temps (ms/flux)"]), 4),
                "materiels differents (memoire : Xeon W-2145 8 c. / RTX 3090) ; GPU non mesure ici")
    for k, v in REF_MEMOIRE["auc"].get(ds, {}).items():
        if k in log.get("auc", {}):
            add(f"Fig. 3.4 [{ds.upper()}]", f"{k} - AUC macro", v, round(float(log["auc"][k]), 4))
    for k, v in REF_MEMOIRE.get("tpr_a_fpr_0.5pct", {}).get(ds, {}).items():
        if k in log.get("tpr_at_0.5pct_fpr", {}):
            add(f"Fig. 3.4 [{ds.upper()}]", f"{k} - TPR a 0,5 % de FPR (%)", v,
                round(100 * float(log["tpr_at_0.5pct_fpr"][k]), 1))
    if "reduction_far_vs_lstm_%" in log:
        add("Sec. 3.6", "Reduction relative du FAR vs LSTM (%)",
            REF_MEMOIRE["reduction_far_vs_lstm_%"].get(ds), log["reduction_far_vs_lstm_%"])
    if "r0_sur_benins_test_%" in log and ds in REF_MEMOIRE["r0_sur_benins_test_%"]:
        add("Sec. 3.6", "Fenetres benines de test certifiees R0 (%)",
            REF_MEMOIRE["r0_sur_benins_test_%"][ds], log["r0_sur_benins_test_%"])
    for k, v in REF_MEMOIRE.get("precision_alertes_%", {}).get(ds, {}).items():
        if k in log.get("precision_alertes_%", {}):
            add("Sec. 3.6", f"Precision des alertes - {k} (%)", v, log["precision_alertes_%"][k])
    for k, v in REF_MEMOIRE["alpha_median"].items():
        if k in log.get("alpha_median", {}):
            add("Sec. 3.7", f"alpha median - {k}", v, round(float(log["alpha_median"][k]), 2))
    if "decomposition_reduction_far_%" in log:
        for k, v in REF_MEMOIRE["decomposition_reduction_far_%"].items():
            if k in log["decomposition_reduction_far_%"]:
                add("Sec. 3.6", f"Decomposition reduction FAR - {k} (%)", v,
                    log["decomposition_reduction_far_%"][k])
    conv = REF_MEMOIRE["convergence_cnn_lstm"].get(ds)
    if conv and "epoques_effectives" in log:
        add("Sec. 3.2", "CNN-LSTM - epoques effectives (arret anticipe)", conv["epoque_arret"],
            log["epoques_effectives"].get("CNN-LSTM"))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "tableau_concordance_memoire.csv"), index=False, encoding="utf-8-sig")
    ecart_res = df[df["reference"].str.startswith(("Tab. 3", "Fig. 3", "Sec. 3"))]
    n_lignes = len(ecart_res)
    ecart_moy = pd.to_numeric(ecart_res["ecart"], errors="coerce").abs().mean()
    txt = ["=== T7 : CONCORDANCE AVEC LE MEMOIRE ===",
           f"Jeu : {ds.upper()}  |  repetitions : {reps}  |  mode : {'DEMO synthetique' if demo else 'donnees reelles'}",
           "",
           "A. Parametres de conception : " + str(len(design)) + " lignes (details dans le CSV).",
           f"B. Resultats compares : {n_lignes} lignes ; ecart absolu moyen = "
           f"{'n/a' if pd.isna(ecart_moy) else f'{ecart_moy:.2f}'}{'' if not demo else ' (attendu en demo)'}.",
           "",
           "Rappel (resume du memoire) : CICIDS2017 -> Acc 98,6 %, F1 98,5 %, FAR 0,42 % (reduction de 60 %"
           " vs LSTM 1,05 %) ; UNSW-NB15 -> Acc 93,4 %, F1 93,0 %, FAR 1,60 % (reduction de 48 % vs 3,10 %).",
           "Ces valeurs ne sont reproducibles que sur les jeux de donnees reels completes ;",
           "en mode --demo, le tableau verifie la conformite du PIPELINE (parametres) et place",
           "les resultats obtenus en regard des references."]

    with open(os.path.join(out, "tableau_concordance_memoire.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt) + "\n\n" + df.to_string(index=False, max_colwidth=60))
    print("\n=== T7 : Concordance avec le memoire (extrait) ===")
    print(df[df["reference"].str.startswith(("Tab. 3.3", "Sec. 3.6"))].head(12).to_string(index=False, max_colwidth=40))
    print(f"[T7] Concordance complete : {os.path.join(out, 'tableau_concordance_memoire.csv')}")
    return df

def run(args):

    reps = max(1, int(getattr(args, "repeats", 1)))
    seeds = (list(CFG["seeds_repetitions"]) * 3)[:reps]
    results = []
    for r, s in enumerate(seeds, 1):
        if reps > 1:
            print(f"\n############ REPETITION {r}/{reps} - germe {s} (Annexe D, protocole 2.9.1) ############")
        CFG["seed"] = int(s)
        results.append(run_once(args))
    out = args.out
    if reps > 1:
        mean_tab = sum(r["tab33"] for r in results) / len(results)
        mean_abl = sum(r["abl_tab"] for r in results) / len(results)
        std_tab = pd.concat([r["tab33"] for r in results]).groupby(level=0).std()
        agg = mean_tab.round(2).astype(str) + " +/- " + std_tab.round(3).astype(str)
        agg.to_csv(os.path.join(out, "tableau_3_3_moyennes_repetitions.csv"), encoding="utf-8-sig")
        mean_tab.to_csv(os.path.join(out, "tableau_3_3_comparaison_modeles_moyenne.csv"))
        mean_abl.to_csv(os.path.join(out, "tableau_3_5_ablation_moyenne.csv"))
        print(f"\n=== Tableau 3.3 : MOYENNES sur {reps} repetitions (protocole 2.9.1) ===")
        print(mean_tab.round(2).to_string())
        print(f"[OK] Ecarts-types inter-repetitions <= {std_tab.max().max():.2f} "
              f"(memoire : jamais > 0,3 pt d'exactitude, 0,12 pt de FAR)")
        tab_final, abl_final, log_final = mean_tab, mean_abl, results[-1]["log"]
    else:
        tab_final = results[0]["tab33"]
        abl_final = results[0]["abl_tab"]
        log_final = results[0]["log"]
    concordance_memoire(log_final, tab_final, abl_final, results[-1]["lat"], out, reps)
    print("\n[T7] Fin : le tableau de concordance met les resultats obtenus en regard de ceux "
          "publies au chapitre 3 du memoire.")
    return tab_final

def parse():
    p = argparse.ArgumentParser(description="IDS hybride CNN-LSTM + regles expertes")
    p.add_argument("--dataset", choices=["cicids", "unsw"], default="cicids")
    p.add_argument("--data_path", default=None, help="Dossier des CSV (CICIDS2017 ou UNSW-NB15)")
    p.add_argument("--demo", action="store_true", help="Jeu synthetique (aucune donnee requise)")
    p.add_argument("--n_demo", type=int, default=36000, help="Taille du jeu synthetique")
    p.add_argument("--epochs", type=int, default=60, help="Epoques maximales (Annexe D : 60, patience 5)")
    p.add_argument("--repeats", type=int, default=3,
                   help="Repetitions avec germes 42/137/2024 (Annexe D, protocole 2.9.1) ; "
                        "moyennes du Tableau 3.3 rapportees. Mettre 1 pour une execution rapide.")
    p.add_argument("--out", default="resultats_ids")
    p.add_argument("--window_study", action="store_true", help="Etude de la fenetre 5/10/20")
    return p.parse_args()

if __name__ == "__main__":
    run(parse())
