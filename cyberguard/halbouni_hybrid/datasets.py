"""Chargement, nettoyage strict et prétraitement (StandardScaler, SelectKBest, Stratified K-Fold)
pour les 3 jeux de données de référence : CIC-IDS2017, UNSW-NB15 et WSN-DS.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

# Classes multiclasses exactes selon le Tableau 2 de Halbouni et al. (IEEE Access 2022)
CICIDS_HALBOUNI_CLASSES: list[str] = [
    "Normal",
    "PortScan",
    "Web Attack",
    "FTP-Patator",
    "SSH-Patator",
    "DoS",
]

UNSW_HALBOUNI_CLASSES: list[str] = [
    "Normal",
    "Generic",
    "Exploits",
    "Fuzzers",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms",
]

WSN_HALBOUNI_CLASSES: list[str] = [
    "Normal",
    "Flooding",
    "TDMA",
    "Grayhole",
    "Blackhole",
]

OPTIMAL_K_FEATURES: dict[str, int] = {
    "cicids2017": 50,
    "unsw_nb15": 42,
    "wsn_ds": 18,
}


@dataclass
class DatasetBundle:
    """Conteneur d'un dataset nettoyé avec cibles binaire et multiclasse."""

    name: str
    X_df: pd.DataFrame
    y_binary: np.ndarray
    y_multi: np.ndarray
    multi_classes: list[str]
    binary_classes: list[str]
    cat_cols: list[str]
    clean_stats: dict[str, Any]


def _map_cicids_label(lbl: str) -> str | None:
    s = str(lbl).replace("\ufffd", "-").strip()
    if s in ("Benign", "BENIGN", "Normal"):
        return "Normal"
    if s.startswith("DoS") or s == "DDoS":
        return "DoS"
    if s == "PortScan":
        return "PortScan"
    if s.startswith("Web Attack"):
        return "Web Attack"
    if s == "FTP-Patator":
        return "FTP-Patator"
    if s == "SSH-Patator":
        return "SSH-Patator"
    return None


def load_and_clean_cicids2017(
    data_dir: str = "data/raw/cicids2017",
    max_normal: int | None = None,
    max_dos: int | None = None,
    seed: int = 42,
) -> DatasetBundle:
    """Charge, nettoie (NaN, +/-inf, doublons) et mappe CIC-IDS2017 selon Halbouni Table 2."""
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if parquet_files:
        df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
    elif csv_files:
        df = pd.concat(
            [pd.read_csv(f, encoding="latin1", low_memory=False) for f in csv_files],
            ignore_index=True,
        )
    else:
        raise FileNotFoundError(f"Aucun fichier CIC-IDS2017 trouvé dans {data_dir}")

    df.columns = [c.strip() for c in df.columns]
    raw_rows = int(len(df))
    raw_cols = int(df.shape[1])

    # Supprime colonnes fuyantes ou dupliquées si présentes
    leak_cols = [
        c for c in ("Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP", "Timestamp", "Source Port", "Src Port")
        if c in df.columns
    ]
    dup_cols = [c for c in df.columns if c.endswith(".1")]
    if leak_cols or dup_cols:
        df = df.drop(columns=leak_cols + dup_cols)

    label_col = "Label" if "Label" in df.columns else "label"
    df["target_multi"] = df[label_col].map(_map_cicids_label)
    df = df.drop(columns=[label_col])
    df = df[df["target_multi"].notna()].copy()
    after_filter = int(len(df))

    # Nettoyage NaN / +/-inf
    df = df.replace([np.inf, -np.inf], np.nan)
    n_nan_inf = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    n_before_dup = int(len(df))

    # Suppression doublons exacts
    df = df.drop_duplicates().reset_index(drop=True)
    n_dups = n_before_dup - int(len(df))
    n_clean_full = int(len(df))
    full_class_counts = df["target_multi"].value_counts().to_dict()

    # Sous-échantillonnage stratifié optionnel des deux classes majoritaires uniquement
    # (conserve 100% des classes minoritaires : PortScan, Web Attack, FTP-Patator, SSH-Patator)
    if max_normal is not None or max_dos is not None:
        parts = []
        for cls_name in CICIDS_HALBOUNI_CLASSES:
            sub = df[df["target_multi"] == cls_name]
            if cls_name == "Normal" and max_normal is not None and len(sub) > max_normal:
                sub = sub.sample(n=max_normal, random_state=seed)
            elif cls_name == "DoS" and max_dos is not None and len(sub) > max_dos:
                sub = sub.sample(n=max_dos, random_state=seed)
            parts.append(sub)
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    y_multi_str = df["target_multi"].to_numpy()
    X_df = df.drop(columns=["target_multi"])
    # Supprime colonnes constantes de variance nulle
    const_cols = [c for c in X_df.columns if X_df[c].nunique() <= 1]
    if const_cols:
        X_df = X_df.drop(columns=const_cols)

    cls_to_idx = {c: i for i, c in enumerate(CICIDS_HALBOUNI_CLASSES)}
    y_multi = np.array([cls_to_idx[s] for s in y_multi_str], dtype=np.int32)
    y_binary = (y_multi != 0).astype(np.int32)

    clean_stats = {
        "dataset": "CIC-IDS2017",
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "after_class_filter": after_filter,
        "nan_inf_removed": n_nan_inf,
        "duplicates_removed": n_dups,
        "clean_rows_full": n_clean_full,
        "working_rows": int(len(X_df)),
        "constant_cols_removed": const_cols,
        "n_features_available": int(X_df.shape[1]),
        "full_class_counts": {k: int(v) for k, v in full_class_counts.items()},
        "working_class_counts": {
            c: int((y_multi == i).sum()) for i, c in enumerate(CICIDS_HALBOUNI_CLASSES)
        },
    }
    return DatasetBundle(
        name="cicids2017",
        X_df=X_df,
        y_binary=y_binary,
        y_multi=y_multi,
        multi_classes=list(CICIDS_HALBOUNI_CLASSES),
        binary_classes=["Normal", "Attack"],
        cat_cols=[],
        clean_stats=clean_stats,
    )


def load_and_clean_unsw_nb15(
    data_dir: str = "data/raw/unsw_nb15",
    seed: int = 42,
) -> DatasetBundle:
    """Charge, nettoie (NaN, +/-inf, doublons) et prépare UNSW-NB15 (42 caractéristiques, 10 classes)."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Aucun CSV UNSW-NB15 trouvé dans {data_dir}")

    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    raw_rows = int(len(df))
    raw_cols = int(df.shape[1])

    # Retire uniquement id et label binaire redondant (on reconstruit y_binary depuis attack_cat)
    drop_cols = [c for c in ("id", "label", "Label", "srcip", "dstip", "stime", "ltime") if c in df.columns]
    df = df.drop(columns=drop_cols)

    df["attack_cat"] = (
        df["attack_cat"]
        .fillna("Normal")
        .astype(str)
        .str.strip()
        .replace({"Backdoors": "Backdoor", "": "Normal"})
    )
    df = df[df["attack_cat"].isin(UNSW_HALBOUNI_CLASSES)].copy()
    after_filter = int(len(df))

    df = df.replace([np.inf, -np.inf], np.nan)
    n_nan_inf = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    n_before_dup = int(len(df))
    df = df.drop_duplicates().reset_index(drop=True)
    n_dups = n_before_dup - int(len(df))

    # Mélange déterministe
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    y_multi_str = df["attack_cat"].to_numpy()
    X_df = df.drop(columns=["attack_cat"])
    cat_cols = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]

    cls_to_idx = {c: i for i, c in enumerate(UNSW_HALBOUNI_CLASSES)}
    y_multi = np.array([cls_to_idx[s] for s in y_multi_str], dtype=np.int32)
    y_binary = (y_multi != 0).astype(np.int32)

    clean_stats = {
        "dataset": "UNSW-NB15",
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "after_class_filter": after_filter,
        "nan_inf_removed": n_nan_inf,
        "duplicates_removed": n_dups,
        "clean_rows_full": int(len(X_df)),
        "working_rows": int(len(X_df)),
        "cat_cols": cat_cols,
        "n_features_available": int(X_df.shape[1]),
        "working_class_counts": {
            c: int((y_multi == i).sum()) for i, c in enumerate(UNSW_HALBOUNI_CLASSES)
        },
    }
    return DatasetBundle(
        name="unsw_nb15",
        X_df=X_df,
        y_binary=y_binary,
        y_multi=y_multi,
        multi_classes=list(UNSW_HALBOUNI_CLASSES),
        binary_classes=["Normal", "Attack"],
        cat_cols=cat_cols,
        clean_stats=clean_stats,
    )


def load_and_clean_wsn_ds(
    data_dir: str = "data/raw/wsn_ds",
    seed: int = 42,
) -> DatasetBundle:
    """Charge, nettoie (NaN, +/-inf, doublons) et prépare WSN-DS (18 caractéristiques LEACH, 5 classes)."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Aucun CSV WSN-DS trouvé dans {data_dir}")

    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    raw_rows = int(len(df))
    raw_cols = int(df.shape[1])

    target_col = "Attack type" if "Attack type" in df.columns else df.columns[-1]
    df[target_col] = (
        df[target_col]
        .astype(str)
        .str.strip()
        .replace({"Scheduling": "TDMA"})
    )
    df = df[df[target_col].isin(WSN_HALBOUNI_CLASSES)].copy()
    after_filter = int(len(df))

    df = df.replace([np.inf, -np.inf], np.nan)
    n_nan_inf = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    n_before_dup = int(len(df))
    df = df.drop_duplicates().reset_index(drop=True)
    n_dups = n_before_dup - int(len(df))

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    y_multi_str = df[target_col].to_numpy()
    X_df = df.drop(columns=[target_col])

    cls_to_idx = {c: i for i, c in enumerate(WSN_HALBOUNI_CLASSES)}
    y_multi = np.array([cls_to_idx[s] for s in y_multi_str], dtype=np.int32)
    y_binary = (y_multi != 0).astype(np.int32)

    clean_stats = {
        "dataset": "WSN-DS",
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "after_class_filter": after_filter,
        "nan_inf_removed": n_nan_inf,
        "duplicates_removed": n_dups,
        "clean_rows_full": int(len(X_df)),
        "working_rows": int(len(X_df)),
        "n_features_available": int(X_df.shape[1]),
        "working_class_counts": {
            c: int((y_multi == i).sum()) for i, c in enumerate(WSN_HALBOUNI_CLASSES)
        },
    }
    return DatasetBundle(
        name="wsn_ds",
        X_df=X_df,
        y_binary=y_binary,
        y_multi=y_multi,
        multi_classes=list(WSN_HALBOUNI_CLASSES),
        binary_classes=["Normal", "Attack"],
        cat_cols=[],
        clean_stats=clean_stats,
    )


def load_and_clean_dataset(
    name: str,
    data_dir: str | None = None,
    max_normal_cicids: int | None = None,
    max_dos_cicids: int | None = None,
    seed: int = 42,
) -> DatasetBundle:
    """Point d'entrée unifié pour charger et nettoyer CIC-IDS2017, UNSW-NB15 ou WSN-DS."""
    if name == "cicids2017":
        return load_and_clean_cicids2017(
            data_dir=data_dir or "data/raw/cicids2017",
            max_normal=max_normal_cicids,
            max_dos=max_dos_cicids,
            seed=seed,
        )
    if name == "unsw_nb15":
        return load_and_clean_unsw_nb15(data_dir=data_dir or "data/raw/unsw_nb15", seed=seed)
    if name == "wsn_ds":
        return load_and_clean_wsn_ds(data_dir=data_dir or "data/raw/wsn_ds", seed=seed)
    raise ValueError(f"Dataset inconnu : {name}")


def encode_features_leak_free(
    X_tr_df: pd.DataFrame,
    X_va_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Encode les variables catégorielles (OrdinalEncoder appris uniquement sur Train)."""
    feature_names = list(X_tr_df.columns)
    X_tr = X_tr_df.copy()
    X_va = X_va_df.copy()
    X_te = X_te_df.copy()

    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols].astype(str))
        X_va[cat_cols] = enc.transform(X_va[cat_cols].astype(str))
        X_te[cat_cols] = enc.transform(X_te[cat_cols].astype(str))

    return (
        X_tr.to_numpy(dtype=np.float32),
        X_va.to_numpy(dtype=np.float32),
        X_te.to_numpy(dtype=np.float32),
        feature_names,
    )


def prepare_fold_data(
    bundle: DatasetBundle,
    task: str = "binary",
    n_features: int | None = None,
    k_folds: int = 8,
    fold_index: int = 0,
    seed: int = 42,
    test_size: float = 0.20,
) -> dict[str, Any]:
    """Découpe 80/20 (Train+Val / Test indépendant), puis Stratified K-Fold sur les 80%,
    applique StandardScaler et SelectKBest(f_classif) STRICTEMENT sur le pli d'entraînement.
    """
    y_target = bundle.y_binary if task == "binary" else bundle.y_multi
    classes = bundle.binary_classes if task == "binary" else bundle.multi_classes

    idx_all = np.arange(len(bundle.X_df))
    # Stratification toujours sur y_multi pour préserver les attaques rares dans le test 20%
    idx_trainval, idx_test = train_test_split(
        idx_all,
        test_size=test_size,
        stratify=bundle.y_multi,
        random_state=seed,
    )

    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    splits = list(skf.split(idx_trainval, y_target[idx_trainval]))
    tr_rel, va_rel = splits[fold_index % k_folds]
    idx_train = idx_trainval[tr_rel]
    idx_val = idx_trainval[va_rel]

    X_tr_raw, X_va_raw, X_te_raw, feature_names = encode_features_leak_free(
        bundle.X_df.iloc[idx_train],
        bundle.X_df.iloc[idx_val],
        bundle.X_df.iloc[idx_test],
        bundle.cat_cols,
    )

    y_tr = y_target[idx_train]
    y_va = y_target[idx_val]
    y_te = y_target[idx_test]

    # Transformation logarithmique signée (stabilise les queues lourdes réseau type Flow Bytes/s)
    # suivie du StandardScaler (Eq. 2 : moyenne 0, écart-type 1) appris STRICTEMENT sur Train
    def _signed_log1p(arr: np.ndarray) -> np.ndarray:
        return np.sign(arr) * np.log1p(np.abs(arr))

    scaler = StandardScaler()
    X_tr_sc = np.clip(scaler.fit_transform(_signed_log1p(X_tr_raw)), -10.0, 10.0).astype(np.float32)
    X_va_sc = np.clip(scaler.transform(_signed_log1p(X_va_raw)), -10.0, 10.0).astype(np.float32)
    X_te_sc = np.clip(scaler.transform(_signed_log1p(X_te_raw)), -10.0, 10.0).astype(np.float32)

    # SelectKBest (f_classif) appris sur Train uniquement
    k_use = min(n_features or OPTIMAL_K_FEATURES[bundle.name], X_tr_sc.shape[1])
    if k_use < X_tr_sc.shape[1]:
        selector = SelectKBest(score_func=f_classif, k=k_use)
        X_tr_sel = selector.fit_transform(X_tr_sc, y_tr).astype(np.float32)
        X_va_sel = selector.transform(X_va_sc).astype(np.float32)
        X_te_sel = selector.transform(X_te_sc).astype(np.float32)
        scores = np.nan_to_num(selector.scores_, nan=0.0, posinf=0.0, neginf=0.0)
        sel_idx = selector.get_support(indices=True)
    else:
        selector = SelectKBest(score_func=f_classif, k="all").fit(X_tr_sc, y_tr)
        scores = np.nan_to_num(selector.scores_, nan=0.0, posinf=0.0, neginf=0.0)
        X_tr_sel, X_va_sel, X_te_sel = X_tr_sc, X_va_sc, X_te_sc
        sel_idx = np.arange(X_tr_sc.shape[1])

    selected_feature_names = [feature_names[i] for i in sel_idx]

    return {
        "X_tr_seq": X_tr_sel[..., np.newaxis],
        "X_va_seq": X_va_sel[..., np.newaxis],
        "X_te_seq": X_te_sel[..., np.newaxis],
        "X_tr_raw": X_tr_raw,
        "X_va_raw": X_va_raw,
        "X_te_raw": X_te_raw,
        "y_tr": y_tr,
        "y_va": y_va,
        "y_te": y_te,
        "y_te_multi": bundle.y_multi[idx_test],
        "classes": classes,
        "feature_names": feature_names,
        "selected_features": selected_feature_names,
        "feature_scores": {feature_names[i]: float(scores[i]) for i in range(len(feature_names))},
        "n_features": int(len(selected_feature_names)),
    }
