"""Collecte d'événements réseau (DataFrame, CSV, dictionnaires et journaux Zeek conn.log)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_zeek_conn_log(source: str | Path | list[str]) -> pd.DataFrame:
    """Parse un journal Zeek conn.log (format TSV avec #fields ou format JSON Lines)."""
    if isinstance(source, (str, Path)):
        lines = Path(source).read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        lines = list(source)

    non_empty = [ln.strip("\r\n") for ln in lines if ln.strip()]
    if not non_empty:
        return pd.DataFrame()

    # Format JSON Lines Zeek
    if non_empty[0].lstrip().startswith("{"):
        records = [json.loads(ln) for ln in non_empty if not ln.startswith("#")]
        return pd.DataFrame(records)

    # Format TSV standard Zeek (#separator \x09, #fields ...)
    sep = "\t"
    fields: list[str] | None = None
    unset_field = "-"
    rows: list[list[str]] = []

    for ln in non_empty:
        if ln.startswith("#separator"):
            raw_sep = ln.split(" ", 1)[1].strip()
            sep = "\t" if raw_sep == r"\x09" else raw_sep
        elif ln.startswith("#unset_field"):
            unset_field = ln.split(sep, 1)[1].strip() if sep in ln else "-"
        elif ln.startswith("#fields"):
            parts = ln.split(sep)
            fields = [p.strip() for p in parts[1:]]
        elif ln.startswith("#"):
            continue
        else:
            rows.append(ln.split(sep))

    if not fields:
        raise ValueError("En-tête Zeek '#fields' introuvable dans conn.log.")

    df = pd.DataFrame(rows, columns=fields[: len(rows[0])] if rows else fields)
    df = df.replace(unset_field, np.nan)
    return df


def zeek_to_canonical_flows(df_zeek: pd.DataFrame) -> pd.DataFrame:
    """Convertit un DataFrame Zeek conn.log vers les variables canoniques de flux réseau."""
    if df_zeek.empty:
        return pd.DataFrame()

    def _num(col: str, default: float = 0.0) -> np.ndarray:
        if col not in df_zeek.columns:
            return np.full(len(df_zeek), default, dtype=float)
        return pd.to_numeric(df_zeek[col], errors="coerce").fillna(default).to_numpy(dtype=float)

    dur_sec = np.maximum(_num("duration", 0.0), 1e-6)
    orig_bytes = _num("orig_bytes", 0.0)
    resp_bytes = _num("resp_bytes", 0.0)
    orig_pkts = _num("orig_pkts", 0.0)
    resp_pkts = _num("resp_pkts", 0.0)
    total_bytes = orig_bytes + resp_bytes
    total_pkts = np.maximum(orig_pkts + resp_pkts, 1.0)

    history = (
        df_zeek["history"].fillna("").astype(str)
        if "history" in df_zeek.columns
        else pd.Series([""] * len(df_zeek))
    )

    out = pd.DataFrame({
        "timestamp": _num("ts", 0.0),
        "src_id": df_zeek.get("id.orig_h", pd.Series(["unknown"] * len(df_zeek))).astype(str),
        "dst_ip": df_zeek.get("id.resp_h", pd.Series(["unknown"] * len(df_zeek))).astype(str),
        "Destination Port": _num("id.resp_p", 0.0),
        "Flow Duration": dur_sec * 1e6,  # convention microsecondes CICFlowMeter
        "Total Fwd Packets": orig_pkts,
        "Total Backward Packets": resp_pkts,
        "Flow Bytes/s": total_bytes / dur_sec,
        "Flow Packets/s": (orig_pkts + resp_pkts) / dur_sec,
        "Packet Length Mean": total_bytes / total_pkts,
        "SYN Flag Count": history.str.contains("S", case=False, regex=False).astype(float),
        "ACK Flag Count": history.str.contains("A", case=False, regex=False).astype(float),
        "FIN Flag Count": history.str.contains("F", case=False, regex=False).astype(float),
        "conn_state": df_zeek.get("conn_state", pd.Series(["OTH"] * len(df_zeek))).astype(str),
        "service": df_zeek.get("service", pd.Series(["-"] * len(df_zeek))).astype(str),
    })
    return out


def collect_network_events(
    source: str | Path | pd.DataFrame | list[dict[str, Any]],
    fmt: str = "auto",
) -> pd.DataFrame:
    """Collecte et normalise les événements réseau depuis CSV, DataFrame, dicts ou Zeek."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    elif isinstance(source, list):
        df = pd.DataFrame(source)
    elif isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Source réseau introuvable : {source}")
        is_zeek = fmt == "zeek" or (fmt == "auto" and (p.name.endswith(".log") or "conn" in p.name.lower() and p.suffix != ".csv"))
        if is_zeek:
            df = zeek_to_canonical_flows(parse_zeek_conn_log(p))
        else:
            df = pd.read_csv(p, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
    else:
        raise TypeError(f"Type de source réseau non supporté : {type(source).__name__}")

    if fmt == "zeek" and "id.orig_h" in df.columns:
        df = zeek_to_canonical_flows(df)

    # Normalise les alias d'IP source éventuels
    if "src_id" not in df.columns:
        for cand in ("src_ip", "Source IP", "Src IP", "srcip", "id.orig_h"):
            if cand in df.columns:
                df["src_id"] = df[cand].astype(str)
                break
    return df.reset_index(drop=True)
