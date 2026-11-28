"""Prétraitement déterministe, découpage sans fuite, fenêtrage et sauvegarde des artefacts."""

from __future__ import annotations

import json
import os
import pickle
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from .schemas import CIC_KEY_COLS, DEFAULT_CFG, UNSW_ALIAS

try:
    from imblearn.over_sampling import SMOTE as _ImbSMOTE
    HAS_IMB = True
except Exception:
    HAS_IMB = False


def clean_flows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remplace ±inf par NaN, supprime les lignes incomplètes et les doublons."""
    n0 = len(df)
    cleaned = df.replace([np.inf, -np.inf], np.nan)
    n_nan = int(cleaned.isna().any(axis=1).sum())
    cleaned = cleaned.dropna()
    n1 = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    n2 = len(cleaned)
    stats = {
        "lignes_initiales": n0,
        "lignes_nan_inf": n_nan,
        "doublons": n1 - n2,
        "lignes_finales": n2,
    }
    return cleaned.reset_index(drop=True), stats


def _deterministic_hash_bucket(value: str, n_buckets: int = 16) -> int:
    """Hachage déterministe indépendant du PYTHONHASHSEED via CRC32."""
    return zlib.crc32(str(value).encode("utf-8")) % n_buckets


class DeterministicCategoricalEncoder:
    """Encodeur catégoriel reproductible conservant le schéma exact des colonnes."""

    def __init__(self, max_onehot_cardinality: int = 15, hash_dims: int = 16) -> None:
        self.max_onehot_cardinality = max_onehot_cardinality
        self.hash_dims = hash_dims
        self.one_hot_categories: dict[str, list[str]] = {}
        self.hashed_cols: list[str] = []
        self.numeric_cols: list[str] = []
        self.feature_columns: list[str] = []

    def fit(self, df: pd.DataFrame) -> "DeterministicCategoricalEncoder":
        """Apprend les colonnes numériques et catégorielles sur le jeu d'entraînement."""
        self.one_hot_categories = {}
        self.hashed_cols = []
        self.numeric_cols = []

        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                self.numeric_cols.append(col)
            else:
                vals = sorted(df[col].astype(str).unique().tolist())
                if len(vals) <= self.max_onehot_cardinality:
                    self.one_hot_categories[col] = vals
                else:
                    self.hashed_cols.append(col)

        feature_cols = list(self.numeric_cols)
        for col, cats in self.one_hot_categories.items():
            feature_cols.extend([f"{col}_{cat}" for cat in cats])
        for col in self.hashed_cols:
            feature_cols.extend([f"{col}_h{i}" for i in range(self.hash_dims)])
        self.feature_columns = feature_cols
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforme un DataFrame en respectant strictement l'ordre de feature_columns."""
        parts: dict[str, np.ndarray] = {}
        n = len(df)

        for col in self.numeric_cols:
            if col in df.columns:
                parts[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            else:
                parts[col] = np.zeros(n, dtype=np.float64)

        for col, cats in self.one_hot_categories.items():
            series = df[col].astype(str) if col in df.columns else pd.Series([""] * n)
            for cat in cats:
                parts[f"{col}_{cat}"] = (series.to_numpy() == cat).astype(np.float64)

        for col in self.hashed_cols:
            buckets = np.zeros((n, self.hash_dims), dtype=np.float64)
            if col in df.columns:
                idx = df[col].astype(str).map(
                    lambda s: _deterministic_hash_bucket(s, self.hash_dims)
                ).to_numpy()
                buckets[np.arange(n), idx] = 1.0
            for i in range(self.hash_dims):
                parts[f"{col}_h{i}"] = buckets[:, i]

        return pd.DataFrame(parts, columns=self.feature_columns, index=df.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ajuste puis transforme le DataFrame."""
        return self.fit(df).transform(df)

    def to_dict(self) -> dict[str, Any]:
        """Sérialise l'état de l'encodeur en dictionnaire JSON-compatible."""
        return {
            "max_onehot_cardinality": self.max_onehot_cardinality,
            "hash_dims": self.hash_dims,
            "one_hot_categories": self.one_hot_categories,
            "hashed_cols": self.hashed_cols,
            "numeric_cols": self.numeric_cols,
            "feature_columns": self.feature_columns,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeterministicCategoricalEncoder":
        """Reconstruit un encodeur à partir d'un dictionnaire sauvegardé."""
        enc = cls(
            max_onehot_cardinality=int(data["max_onehot_cardinality"]),
            hash_dims=int(data["hash_dims"]),
        )
        enc.one_hot_categories = {k: list(v) for k, v in data["one_hot_categories"].items()}
        enc.hashed_cols = list(data["hashed_cols"])
        enc.numeric_cols = list(data["numeric_cols"])
        enc.feature_columns = list(data["feature_columns"])
        return enc


def assign_session_blocks(
    y: np.ndarray,
    groups: np.ndarray | None = None,
    block_size: int = 50,
) -> np.ndarray:
    """Regroupe les flux contigus en blocs de session sans mélanger les frontières."""
    n = len(y)
    block_ids = np.zeros(n, dtype=np.int64)
    if n == 0:
        return block_ids

    if groups is not None:
        g_arr = np.asarray(groups)
        changes = np.flatnonzero(g_arr[1:] != g_arr[:-1]) + 1
        starts = np.r_[0, changes]
        ends = np.r_[changes, n]
        for bid, (s, e) in enumerate(zip(starts, ends)):
            block_ids[s:e] = bid
        return block_ids

    # Sans identifiant de source, découpe par segments contigus de taille bornée
    bid = 0
    pos = 0
    while pos < n:
        end = min(pos + block_size, n)
        # Évite de laisser un reliquat trop court en fin de bloc
        if 0 < (n - end) < max(10, block_size // 3):
            end = n
        block_ids[pos:end] = bid
        bid += 1
        pos = end
    return block_ids


def split_by_blocks(
    y: np.ndarray,
    block_ids: np.ndarray,
    split: tuple[float, float, float] = (0.70, 0.10, 0.20),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Découpe train/val/test au niveau des blocs de session (zéro fuite entre ensembles)."""
    unique_blocks = np.unique(block_ids)
    if len(unique_blocks) < 3:
        raise ValueError("Nombre de blocs insuffisant (< 3) pour séparer train/val/test sans fuite.")

    # Associe à chaque bloc son étiquette majoritaire pour stratifier
    block_labels = np.empty(len(unique_blocks), dtype=y.dtype)
    for i, bid in enumerate(unique_blocks):
        vals, cnts = np.unique(y[block_ids == bid], return_counts=True)
        block_labels[i] = vals[np.argmax(cnts)]

    val_test_ratio = split[1] + split[2]
    test_rel_ratio = split[2] / max(val_test_ratio, 1e-9)

    def _safe_split(items: np.ndarray, labels: np.ndarray, test_size: float) -> tuple[np.ndarray, np.ndarray]:
        vc = pd.Series(labels).value_counts()
        strat = labels if (vc.min() >= 2 and len(items) * test_size >= len(vc)) else None
        return train_test_split(items, test_size=test_size, stratify=strat, random_state=seed)

    b_tr, b_tmp = _safe_split(unique_blocks, block_labels, val_test_ratio)
    tmp_mask = np.isin(unique_blocks, b_tmp)
    b_va, b_te = _safe_split(b_tmp, block_labels[tmp_mask], test_rel_ratio)

    i_tr = np.flatnonzero(np.isin(block_ids, b_tr))
    i_va = np.flatnonzero(np.isin(block_ids, b_va))
    i_te = np.flatnonzero(np.isin(block_ids, b_te))
    return np.sort(i_tr), np.sort(i_va), np.sort(i_te)


def select_features(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    feature_names: list[str],
    n_keep: int,
    seed: int = 42,
    fast_mode: bool = False,
) -> tuple[list[int], pd.DataFrame]:
    """Sélectionne les caractéristiques par consensus 2/3 (IM + RF/XGB + RFE)."""
    n_sample = min(len(X_tr), 10000 if fast_mode else 20000)
    idx = np.random.RandomState(seed).choice(len(X_tr), n_sample, replace=False)
    Xs, ys = X_tr[idx], y_tr[idx]

    mi = mutual_info_classif(Xs, ys, random_state=seed)
    n_trees = 60 if fast_mode else 300
    rf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=seed).fit(Xs, ys)
    imp = rf.feature_importances_

    imp_x = None
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(
            n_estimators=n_trees, max_depth=6, learning_rate=0.1,
            tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0,
            eval_metric="mlogloss",
        ).fit(Xs, ys)
        imp_x = xgb.feature_importances_
    except Exception:
        pass

    emb = imp / (imp.max() + 1e-12)
    if imp_x is not None:
        emb = emb + imp_x / (imp_x.max() + 1e-12)

    rfe = RFE(
        RandomForestClassifier(n_estimators=30, n_jobs=-1, random_state=seed),
        n_features_to_select=n_keep,
        step=max(1, len(feature_names) // 8),
    ).fit(Xs, ys)

    top_k = lambda s: set(np.argsort(s)[::-1][:n_keep])
    sets = [top_k(mi), top_k(emb), set(np.flatnonzero(rfe.support_))]
    votes = np.zeros(len(feature_names), dtype=int)
    for s in sets:
        for i in s:
            votes[i] += 1

    order = sorted(range(len(feature_names)), key=lambda i: (-votes[i], -imp[i]))
    chosen = [i for i in order if votes[i] >= 2][:n_keep]
    if len(chosen) < n_keep:
        chosen += [i for i in order if i not in chosen][: n_keep - len(chosen)]
    chosen = sorted(chosen)

    mi_norm = mi / (mi.max() + 1e-12)
    table = pd.DataFrame({
        "feature": feature_names,
        "MI_norm": mi_norm,
        "RF_imp": imp,
        "XGB_gain": (imp_x / (imp_x.max() + 1e-12)) if imp_x is not None else np.nan,
        "votes": votes,
    }).sort_values("MI_norm", ascending=False).reset_index(drop=True)
    return chosen, table


def make_windows(
    X: np.ndarray,
    y: np.ndarray | None,
    window: int,
    groups: np.ndarray | None = None,
    return_indices: bool = False,
) -> tuple[Any, ...]:
    """Construit des fenêtres glissantes de taille W sans traverser les frontières de groupes."""
    if groups is None:
        n = len(X) - window + 1
        if n <= 0:
            raise ValueError(f"Pas assez de flux ({len(X)}) pour une fenêtre de taille {window}.")
        win_idx = np.arange(n)[:, None] + np.arange(window)[None, :]
    else:
        g_arr = np.asarray(groups)
        rupt = np.flatnonzero(np.r_[True, g_arr[1:] != g_arr[:-1], True])
        idx_list = []
        for start, end in zip(rupt[:-1], rupt[1:]):
            if end - start >= window:
                idx_list.append(
                    np.arange(start, end - window + 1)[:, None] + np.arange(window)[None, :]
                )
        if not idx_list:
            raise ValueError("Aucune séquence de session assez longue pour construire les fenêtres.")
        win_idx = np.vstack(idx_list)

    W_X = X[win_idx]
    W_y = y[win_idx[:, -1]] if y is not None else None
    if return_indices:
        return W_X, W_y, win_idx
    return W_X, W_y


def smote_simple(
    X: np.ndarray,
    y: np.ndarray,
    target_counts: dict[int, int],
    k: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Implémentation de repli SMOTE par interpolation k-NN."""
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
        ys.append(np.full(n_add, cls, dtype=y.dtype))
    return np.vstack(Xs), np.concatenate(ys)


def rebalance_windows(
    W_X: np.ndarray,
    W_y: np.ndarray,
    dataset: str = "cicids",
    seed: int = 42,
    fast_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[int, int]]]:
    """Rééquilibre les fenêtres temporelles réelles (sous-échantillonnage + SMOTE en espace fenêtre)."""
    n_win, w_len, n_feat = W_X.shape
    X_flat = W_X.reshape(n_win, w_len * n_feat)

    counts = pd.Series(W_y).value_counts().to_dict()
    maj = max(counts, key=counts.get)
    rng = np.random.RandomState(seed)

    cap = (
        int(0.33 * len(W_y))
        if fast_mode
        else (DEFAULT_CFG["benign_cap_cicids"] if dataset == "cicids" else DEFAULT_CFG["benign_cap_unsw"])
    )
    cap = min(cap, counts[maj])
    idx_maj = np.flatnonzero(W_y == maj)
    keep_maj = rng.choice(idx_maj, cap, replace=False)

    mask = np.ones(len(W_y), dtype=bool)
    mask[idx_maj] = False
    mask[keep_maj] = True
    X_sub, y_sub = X_flat[mask], W_y[mask]

    counts_sub = pd.Series(y_sub).value_counts().to_dict()
    floor = (
        max(int(0.04 * len(y_sub)), 200)
        if fast_mode
        else (DEFAULT_CFG["smote_floor_cicids"] if dataset == "cicids" else DEFAULT_CFG["smote_floor_unsw"])
    )
    target = {int(c): int(floor) for c, n in counts_sub.items() if n < floor}

    rare = [c for c, n in counts_sub.items() if n < 0.0005 * len(y_sub)]
    for c in rare:
        target[int(c)] = (
            max(counts_sub[c] * 4, 120)
            if fast_mode
            else max(DEFAULT_CFG["smote_floor_rare"], counts_sub[c] * 3)
        )

    strategy = {c: t for c, t in target.items() if t > counts_sub.get(c, 0)}
    if not strategy:
        Xr, yr = X_sub, y_sub
    elif HAS_IMB and min(counts_sub.values()) >= 2:
        try:
            ks = max(1, min(5, min(counts_sub.values()) - 1))
            sm = _ImbSMOTE(sampling_strategy=strategy, k_neighbors=ks, random_state=seed)
            Xr, yr = sm.fit_resample(X_sub, y_sub)
        except Exception:
            Xr, yr = smote_simple(X_sub, y_sub, strategy, seed=seed)
    else:
        Xr, yr = smote_simple(X_sub, y_sub, strategy, seed=seed)

    # Mélange les fenêtres équilibrées pour les mini-lots d'entraînement
    perm = rng.permutation(len(yr))
    W_bal = Xr[perm].reshape(-1, w_len, n_feat)
    y_bal = yr[perm]

    stats = {
        "avant": {int(k): int(v) for k, v in pd.Series(W_y).value_counts().sort_index().items()},
        "apres": {int(k): int(v) for k, v in pd.Series(y_bal).value_counts().sort_index().items()},
    }
    return W_bal, y_bal, stats


def resolve_key_columns(feature_columns: list[str], dataset: str, is_synthetic: bool) -> tuple[list[str], list[int]]:
    """Retourne les noms canoniques des variables clés et leurs indices dans feature_columns."""
    if dataset == "cicids" or is_synthetic:
        pairs = [(c, c) for c in CIC_KEY_COLS if c in feature_columns]
    else:
        pairs = [(k, v) for k, v in UNSW_ALIAS.items() if v in feature_columns]
    key_names = [k for k, _ in pairs]
    key_indices = [feature_columns.index(v) for _, v in pairs]
    return key_names, key_indices


@dataclass
class DatasetArtifacts:
    """Artefacts de prétraitement sauvegardables et rechargeables pour l'inférence."""

    dataset: str
    classes: list[str]
    benign_name: str
    benign_idx: int
    window: int
    cat_encoder: DeterministicCategoricalEncoder
    scaler: MinMaxScaler
    chosen_indices: list[int]
    chosen_features: list[str]
    key_names: list[str]
    key_indices: list[int]
    is_synthetic: bool = False
    label_encoder: LabelEncoder = field(init=False)

    def __post_init__(self) -> None:
        self.label_encoder = LabelEncoder().fit(self.classes)

    def prepare_features_for_inference(
        self,
        df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Transforme un DataFrame brut en vecteurs (X_dl_scaled, X_key_raw, groups)."""
        work = df.copy()
        groups = work["src_id"].astype(str).to_numpy() if "src_id" in work.columns else None
        drop_cols = [c for c in ("label", "src_id") if c in work.columns]
        X_df = self.cat_encoder.transform(work.drop(columns=drop_cols))
        X_raw = X_df.to_numpy(dtype=np.float64)
        X_scaled = self.scaler.transform(X_raw)[:, self.chosen_indices]
        X_key_raw = X_raw[:, self.key_indices].astype(np.float32)
        return X_scaled, X_key_raw, groups

    def save(self, directory: str) -> None:
        """Persiste les métadonnées JSON et le MinMaxScaler (JSON sécurisé sans pickle)."""
        os.makedirs(directory, exist_ok=True)
        meta = {
            "dataset": self.dataset,
            "classes": self.classes,
            "benign_name": self.benign_name,
            "benign_idx": self.benign_idx,
            "window": self.window,
            "chosen_indices": self.chosen_indices,
            "chosen_features": self.chosen_features,
            "key_names": self.key_names,
            "key_indices": self.key_indices,
            "is_synthetic": self.is_synthetic,
            "cat_encoder": self.cat_encoder.to_dict(),
        }
        with open(os.path.join(directory, "dataset_artifacts.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        scaler_payload = {
            "feature_range": list(self.scaler.feature_range),
            "clip": bool(self.scaler.clip),
            "min_": self.scaler.min_.tolist(),
            "scale_": self.scaler.scale_.tolist(),
            "data_min_": self.scaler.data_min_.tolist(),
            "data_max_": self.scaler.data_max_.tolist(),
            "data_range_": self.scaler.data_range_.tolist(),
            "n_features_in_": int(self.scaler.n_features_in_),
            "n_samples_seen_": int(self.scaler.n_samples_seen_),
        }
        with open(os.path.join(directory, "scaler.json"), "w", encoding="utf-8") as f:
            json.dump(scaler_payload, f, indent=2)

    @classmethod
    def load(cls, directory: str) -> "DatasetArtifacts":
        """Recharge les artefacts de prétraitement depuis un dossier (scaler.json prioritaire)."""
        with open(os.path.join(directory, "dataset_artifacts.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        scaler_json = os.path.join(directory, "scaler.json")
        if os.path.exists(scaler_json):
            with open(scaler_json, "r", encoding="utf-8") as f:
                sp = json.load(f)
            scaler = MinMaxScaler(feature_range=tuple(sp["feature_range"]), clip=bool(sp["clip"]))
            scaler.min_ = np.array(sp["min_"], dtype=np.float64)
            scaler.scale_ = np.array(sp["scale_"], dtype=np.float64)
            scaler.data_min_ = np.array(sp["data_min_"], dtype=np.float64)
            scaler.data_max_ = np.array(sp["data_max_"], dtype=np.float64)
            scaler.data_range_ = np.array(sp["data_range_"], dtype=np.float64)
            scaler.n_features_in_ = int(sp["n_features_in_"])
            scaler.n_samples_seen_ = int(sp["n_samples_seen_"])
        else:
            with open(os.path.join(directory, "scaler.pkl"), "rb") as f:
                scaler = pickle.load(f)
        return cls(
            dataset=meta["dataset"],
            classes=list(meta["classes"]),
            benign_name=meta["benign_name"],
            benign_idx=int(meta["benign_idx"]),
            window=int(meta["window"]),
            cat_encoder=DeterministicCategoricalEncoder.from_dict(meta["cat_encoder"]),
            scaler=scaler,
            chosen_indices=list(meta["chosen_indices"]),
            chosen_features=list(meta["chosen_features"]),
            key_names=list(meta["key_names"]),
            key_indices=list(meta["key_indices"]),
            is_synthetic=bool(meta.get("is_synthetic", False)),
        )
