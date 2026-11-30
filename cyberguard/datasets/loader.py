"""Chargement des datasets réseau CICIDS2017, UNSW-NB15 et générateur synthétique isolé."""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from .schemas import (
    CIC_KEY_COLS,
    CICIDS_CLASSES,
    CICIDS_LEAKAGE_COLS,
    UNSW_CLASSES,
    UNSW_DROP_COLS,
)

_CICIDS_SYNTH_COUNTS = [2273097, 231073, 158930, 128027, 10293, 7935, 5897, 1966]
_UNSW_SYNTH_COUNTS = [2218761, 44525, 24246, 18871, 16353, 13987, 2677, 2329, 1511, 174]


def load_cicids(path: str) -> pd.DataFrame:
    """Charge et normalise les CSV ou Parquet CICIDS2017 en excluant les colonnes fuyantes."""
    csv_files = sorted(glob.glob(os.path.join(path, "*.csv")))
    parquet_files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    if csv_files:
        df = pd.concat(
            [pd.read_csv(f, encoding="latin1", low_memory=False) for f in csv_files],
            ignore_index=True,
        )
    elif parquet_files:
        df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
    else:
        raise FileNotFoundError(f"Aucun fichier CSV ou Parquet trouvé dans {path}")
    df.columns = [c.strip() for c in df.columns]

    dup_cols = [c for c in df.columns if c.endswith(".1")]
    if dup_cols:
        df = df.drop(columns=dup_cols)

    # Alias pour schémas CICIDS2017 Parquet (no-metadata)
    col_aliases = {
        "Packet Length Min": "Min Packet Length",
        "Init Fwd Win Bytes": "Init_Win_bytes_forward",
    }
    rename_map = {src: dst for src, dst in col_aliases.items() if src in df.columns and dst not in df.columns}
    if rename_map:
        df = df.rename(columns=rename_map)

    src_col = next((c for c in ("Source IP", "Src IP", "srcip") if c in df.columns), None)
    if src_col:
        df = df.rename(columns={src_col: "src_id"})

    leak_cols = [c for c in CICIDS_LEAKAGE_COLS if c in df.columns]
    if leak_cols:
        df = df.drop(columns=leak_cols)

    if "Label" in df.columns:
        df = df.rename(columns={"Label": "label"})
    df["label"] = (
        df["label"]
        .astype(str)
        .str.replace("\ufffd", "-", regex=False)
        .str.strip()
        .replace({"Benign": "BENIGN"})
    )
    df = df[df["label"].isin(CICIDS_CLASSES)].copy()
    return df.reset_index(drop=True)


def load_unsw(path: str) -> pd.DataFrame:
    """Charge et normalise les CSV UNSW-NB15 (training-set / testing-set)."""
    files = sorted(
        glob.glob(os.path.join(path, "*training-set*.csv"))
        + glob.glob(os.path.join(path, "*testing-set*.csv"))
    )
    if not files:
        files = sorted(glob.glob(os.path.join(path, "*.csv")))
    if not files:
        raise FileNotFoundError(f"Aucun fichier CSV trouvé dans {path}")

    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]

    lab = "attack_cat" if "attack_cat" in df.columns else df.columns[-2]
    if lab != "label" and "label" in df.columns:
        df = df.drop(columns=["label"])
    df = df.rename(columns={lab: "label"})
    df["label"] = (
        df["label"]
        .fillna("Normal")
        .astype(str)
        .str.strip()
        .replace({"Backdoor": "Backdoors", "": "Normal"})
    )

    if "srcip" in df.columns:
        df = df.rename(columns={"srcip": "src_id"})

    drop_cols = [c for c in UNSW_DROP_COLS if c in df.columns and c != "label"]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    df = df[df["label"].isin(UNSW_CLASSES)].copy()
    return df.reset_index(drop=True)


def generate_synthetic_dataset(
    dataset: str = "cicids",
    n_total: int = 36000,
    seed: int = 42,
) -> pd.DataFrame:
    """Génère un jeu de flux réseau synthétique structuré par sessions (tests hors-ligne)."""
    rng = np.random.RandomState(seed)
    classes = CICIDS_CLASSES if dataset == "cicids" else UNSW_CLASSES
    counts = np.array(
        _CICIDS_SYNTH_COUNTS if dataset == "cicids" else _UNSW_SYNTH_COUNTS,
        dtype=float,
    )
    w = np.log10(counts + 10) ** 2.2
    w = w / w.sum()
    n_per = np.maximum((w * n_total).astype(int), 80)
    n_per[0] = int(n_total * 0.45)

    def prof(**kw: float) -> dict[str, float]:
        base = dict(
            dur=12, bps=8, pps=3, fwd=2, port=443, syn=0.1, ack=0.5, fin=0.1,
            plm=5.5, pls=5, iatm=10, iats=10, fplm=5, win=9, bpls=4, minpl=3, fpmax=6,
        )
        base.update(kw)
        return base

    profiles = {
        "BENIGN": prof(),
        "DoS Hulk": prof(dur=11, bps=12, pps=7, fwd=6, port=80, syn=0.1, ack=0.9, plm=6.5, fplm=6, iatm=7, iats=8, bpls=7, fpmax=7.5),
        "PortScan": prof(dur=3, bps=5, pps=8, fwd=0.7, port=-1, syn=0.95, ack=0.05, fin=0.02, plm=2, pls=1, win=6, iatm=4, fpmax=2),
        "DDoS": prof(dur=8, bps=13.5, pps=9.5, fwd=8, port=80, syn=0.3, ack=0.8, plm=6.8, fplm=6.5, iatm=5, iats=6, fpmax=8),
        "DoS GoldenEye": prof(dur=14, bps=9, pps=4.5, fwd=4, port=80, syn=0.02, ack=0.97, fin=0.95, plm=6, iatm=11, iats=11),
        "FTP-Patator": prof(dur=9, bps=7, pps=4, fwd=3, port=21, syn=0.1, ack=0.6, plm=4, pls=2, iatm=9, iats=2, fplm=3),
        "SSH-Patator": prof(dur=9.6, bps=7.5, pps=4, fwd=3, port=22, syn=0.1, ack=0.6, plm=4.6, pls=2.1, iatm=9.4, iats=2.3, fplm=3.5),
        "Bot": prof(dur=10, bps=6, pps=2, fwd=2, port=8080, syn=0.1, ack=0.5, plm=4, pls=2.5, iatm=12, iats=1.5, fplm=3.5),
    }
    if dataset == "unsw":
        keys = list(profiles.keys())
        unsw_profiles = {}
        for i, cls_name in enumerate(classes):
            ref = profiles["BENIGN" if cls_name == "Normal" else keys[1 + (i - 1) % (len(keys) - 1)]].copy()
            if cls_name != "Normal":
                ref["plm"] += 0.1 * i
                ref["bps"] += 0.2 * (i % 3)
            unsw_profiles[cls_name] = ref
        profiles = unsw_profiles

    def build_block(p: dict[str, float], n: int) -> np.ndarray:
        ln = lambda m, sd=0.8: np.exp(rng.normal(m, sd, n))
        port = (
            np.round(rng.uniform(1, 65000, n))
            if p["port"] < 0
            else np.round(np.clip(rng.normal(p["port"], 0.003 * p["port"] + 0.3, n), 1, 65535))
        )
        cols = [
            ln(p["dur"]), ln(p["bps"]), ln(p["pps"]), ln(p["fwd"], 0.6), port,
            rng.binomial(1, p["syn"], n).astype(float),
            rng.binomial(1, p["ack"], n).astype(float),
            rng.binomial(1, p["fin"], n).astype(float),
            ln(p["plm"], 0.5), ln(p["pls"]), ln(p["iatm"]), ln(p["iats"]),
            ln(p["fplm"], 0.5), ln(p["win"]), ln(p["bpls"]), ln(p["minpl"], 0.6), ln(p["fpmax"], 0.6),
        ]
        return np.column_stack(cols)

    sessions = []
    for ci, cls_name in enumerate(classes):
        left = int(n_per[ci])
        while left > 0:
            length = int(min(left, rng.randint(25, 150)))
            sessions.append((cls_name, length))
            left -= length
    rng.shuffle(sessions)

    rows, labs, srcs = [], [], []
    for sess_idx, (cls_name, length) in enumerate(sessions):
        block = build_block(profiles[cls_name], length)
        extra = rng.normal(0, 1, (length, 23)) + 0.15 * classes.index(cls_name) * rng.normal(0, 1, (1, 1))
        rows.append(np.hstack([block, extra]))
        labs.extend([cls_name] * length)
        # Identifiant de session unique par rafale pour garantir la séparation des sessions
        srcs.extend([f"sess_{sess_idx}"] * length)

    cols = CIC_KEY_COLS + [f"feat_{i}" for i in range(23)]
    df = pd.DataFrame(np.vstack(rows), columns=cols)
    df["label"] = labs
    df["src_id"] = srcs

    # Injecte quelques valeurs manquantes / infinies et doublons pour tester clean_flows()
    if len(df) >= 350:
        idx = rng.choice(len(df), 25, replace=False)
        df.loc[idx[:12], "Flow Bytes/s"] = np.nan
        df.loc[idx[12:], "Flow Packets/s"] = np.inf
        df = pd.concat([df, df.sample(300, random_state=seed)], ignore_index=True)
    return df


def load_dataset(
    dataset: str = "cicids",
    data_path: str | None = None,
    n_demo: int = 36000,
    seed: int = 42,
) -> tuple[pd.DataFrame, bool]:
    """Point d'entrée unifié de chargement (réel si data_path fourni, sinon synthétique)."""
    if dataset not in ("cicids", "unsw"):
        raise ValueError(f"Dataset non supporté : {dataset}. Attendu : 'cicids' ou 'unsw'.")
    if data_path:
        df = load_cicids(data_path) if dataset == "cicids" else load_unsw(data_path)
        return df, False
    return generate_synthetic_dataset(dataset, n_total=n_demo, seed=seed), True
