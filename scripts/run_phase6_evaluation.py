"""Protocole reproductible Phase 6 — Audit et évaluation sur CICIDS2017 et UNSW-NB15.

Ce script n'altère jamais les CSV d'origine ni les modules validés de CyberGuard.
Si les datasets réels sont absents de `data/raw/`, il signale précisément leur
absence et n'invente aucune métrique.
"""

from __future__ import annotations

import argparse
import glob
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cyberguard.ai import HybridDeepClassifier, set_global_seed
from cyberguard.datasets import (
    CICIDS_CLASSES,
    DEFAULT_CFG,
    UNSW_CLASSES,
    DatasetArtifacts,
    DeterministicCategoricalEncoder,
    assign_session_blocks,
    clean_flows,
    load_dataset,
    make_windows,
    rebalance_windows,
    resolve_key_columns,
    select_features,
    split_by_blocks,
)
from cyberguard.datasets.schemas import CICIDS_LEAKAGE_COLS, UNSW_DROP_COLS
from cyberguard.evaluation import (
    compare_approaches,
    compute_confusion_matrix,
    compute_per_class_report,
    decompose_far_reduction,
)
from cyberguard.pipeline import PipelineBundle, save_pipeline
from cyberguard.rules import AdaptiveFusion, ExpertRuleEngine


EXPECTED_REAL_DIRS = {
    "cicids": os.path.join("data", "raw", "cicids2017"),
    "unsw": os.path.join("data", "raw", "unsw_nb15"),
}


def collect_environment_metadata() -> dict[str, Any]:
    """Capture les versions exactes des bibliothèques et la configuration d'entraînement."""
    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "tensorflow",
        "keras",
        "imbalanced-learn",
        "streamlit",
    )
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "non installé"

    return {
        "versions": versions,
        "default_cfg": dict(DEFAULT_CFG),
    }


def audit_dataset_directory(dataset: str, data_dir: str) -> dict[str, Any]:
    """Audite les fichiers CSV ou Parquet d'un dataset réel sans jamais modifier les originaux."""
    abs_dir = os.path.abspath(data_dir)
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv"))) if os.path.isdir(data_dir) else []
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet"))) if os.path.isdir(data_dir) else []
    data_files = csv_files if csv_files else parquet_files
    if not data_files:
        return {
            "dataset": dataset,
            "available": False,
            "data_dir": data_dir,
            "abs_dir": abs_dir,
            "file_count": 0,
            "files": [],
            "message": f"Aucun fichier CSV ou Parquet trouvé dans '{data_dir}'.",
        }

    expected_classes = set(CICIDS_CLASSES if dataset == "cicids" else UNSW_CLASSES)
    leak_ref = set(CICIDS_LEAKAGE_COLS if dataset == "cicids" else UNSW_DROP_COLS)
    file_reports: list[dict[str, Any]] = []
    total_rows = 0
    total_missing_or_inf = 0
    label_counts_total: dict[str, int] = {}

    for fp in data_files:
        if fp.endswith(".parquet"):
            df = pd.read_parquet(fp)
        else:
            encoding = "latin1" if dataset == "cicids" else "utf-8"
            df = pd.read_csv(fp, encoding=encoding, low_memory=False)
        cols = [c.strip() for c in df.columns]
        df.columns = cols

        n_rows = int(len(df))
        total_rows += n_rows
        n_inf = int(np.isinf(df.select_dtypes(include=[np.number])).to_numpy().sum())
        n_nan_rows = int(df.isna().any(axis=1).sum())
        total_missing_or_inf += n_nan_rows + n_inf
        n_dups = int(df.duplicated().sum())

        dup_col_names = [c for c in cols if c.endswith(".1")]
        present_leak = sorted(c for c in cols if c in leak_ref)

        label_col = "Label" if "Label" in cols else ("attack_cat" if "attack_cat" in cols else cols[-1])
        labels_norm = (
            df[label_col]
            .fillna("Normal" if dataset == "unsw" else "MISSING")
            .astype(str)
            .str.replace("\ufffd", "-", regex=False)
            .str.strip()
        )
        if dataset == "cicids":
            labels_norm = labels_norm.replace({"Benign": "BENIGN"})
        if dataset == "unsw":
            labels_norm = labels_norm.replace({"Backdoor": "Backdoors", "": "Normal"})
        vc = labels_norm.value_counts().to_dict()
        for k, v in vc.items():
            label_counts_total[str(k)] = label_counts_total.get(str(k), 0) + int(v)

        unknown_labels = sorted(k for k in vc.keys() if k not in expected_classes)
        file_reports.append({
            "filename": os.path.basename(fp),
            "size_bytes": int(os.path.getsize(fp)),
            "rows": n_rows,
            "columns": int(len(cols)),
            "duplicate_dot1_cols": dup_col_names,
            "leakage_cols_detected": present_leak,
            "rows_with_nan": n_nan_rows,
            "inf_cells": n_inf,
            "exact_duplicate_rows": n_dups,
            "label_column": label_col,
            "unknown_labels": unknown_labels,
        })

    return {
        "dataset": dataset,
        "available": True,
        "data_dir": data_dir,
        "abs_dir": abs_dir,
        "file_count": len(data_files),
        "total_rows_raw": total_rows,
        "total_missing_or_inf_events": total_missing_or_inf,
        "label_distribution_raw": dict(sorted(label_counts_total.items(), key=lambda kv: -kv[1])),
        "files": file_reports,
    }


def evaluate_dataset_protocol(
    dataset: str,
    data_path: str | None,
    output_dir: str = os.path.join("reports", "phase6"),
    models_dir: str = "models",
    epochs: int = int(DEFAULT_CFG["max_epochs"]),
    seed: int = int(DEFAULT_CFG["seed"]),
    demo_synthetic: bool = False,
    n_demo: int = 12000,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Exécute le protocole complet (audit, split sans fuite, métriques par approche, export)."""
    if not demo_synthetic:
        audit = audit_dataset_directory(dataset, data_path or EXPECTED_REAL_DIRS[dataset])
        if not audit["available"]:
            return {"executed": False, "audit": audit}
    else:
        audit = {
            "dataset": dataset,
            "available": True,
            "synthetic_dry_run": True,
            "n_demo": n_demo,
        }

    set_global_seed(seed)
    t_total_0 = time.time()

    raw_df, is_synthetic = load_dataset(
        dataset=dataset,
        data_path=None if demo_synthetic else data_path,
        n_demo=n_demo,
        seed=seed,
    )
    cleaned_df, clean_stats = clean_flows(raw_df)

    classes = CICIDS_CLASSES if dataset == "cicids" else UNSW_CLASSES
    benign_name = classes[0]
    le = LabelEncoder().fit(classes)
    y_all = le.transform(cleaned_df["label"].to_numpy())
    benign_idx = int(le.transform([benign_name])[0])

    groups_raw = cleaned_df["src_id"].astype(str).to_numpy() if "src_id" in cleaned_df.columns else None
    window = int(DEFAULT_CFG["window"])

    # 1. Séparation stricte par blocs (zéro chevauchement entre ensembles)
    block_ids = assign_session_blocks(y_all, groups=groups_raw, block_size=max(window * 5, 50))
    i_tr, i_va, i_te = split_by_blocks(y_all, block_ids, split=DEFAULT_CFG["split"], seed=seed)

    b_tr, b_va, b_te = block_ids[i_tr], block_ids[i_va], block_ids[i_te]
    assert set(np.unique(b_tr)).isdisjoint(set(np.unique(b_va))), "Fuite de blocs train/val"
    assert set(np.unique(b_tr)).isdisjoint(set(np.unique(b_te))), "Fuite de blocs train/test"
    assert set(np.unique(b_va)).isdisjoint(set(np.unique(b_te))), "Fuite de blocs val/test"

    # 2. Encodage, normalisation et sélection appris exclusivement sur train
    drop_cols = ["label"] + (["src_id"] if groups_raw is not None else [])
    X_features_df = cleaned_df.drop(columns=drop_cols)
    cat_encoder = DeterministicCategoricalEncoder().fit(X_features_df.iloc[i_tr])
    X_encoded_df = cat_encoder.transform(X_features_df)
    feature_columns = list(X_encoded_df.columns)
    X_raw = X_encoded_df.to_numpy(dtype=np.float64)

    scaler = MinMaxScaler().fit(X_raw[i_tr])
    X_scaled_all = scaler.transform(X_raw)

    n_keep_target = DEFAULT_CFG["n_features_cicids"] if dataset == "cicids" else DEFAULT_CFG["n_features_unsw"]
    n_keep = min(int(n_keep_target), X_scaled_all.shape[1])
    chosen_indices, fs_table = select_features(
        X_scaled_all[i_tr], y_all[i_tr], feature_columns, n_keep, seed=seed, fast_mode=fast_mode
    )
    chosen_features = [feature_columns[i] for i in chosen_indices]
    key_names, key_indices = resolve_key_columns(feature_columns, dataset, is_synthetic)

    # 3. Fenêtrage intra-bloc
    W_tr_raw, y_tr_win, idx_tr_win = make_windows(
        X_scaled_all[i_tr][:, chosen_indices], y_all[i_tr], window, groups=b_tr, return_indices=True
    )
    W_va, y_va, idx_va_win = make_windows(
        X_scaled_all[i_va][:, chosen_indices], y_all[i_va], window, groups=b_va, return_indices=True
    )
    W_te, y_te, idx_te_win = make_windows(
        X_scaled_all[i_te][:, chosen_indices], y_all[i_te], window, groups=b_te, return_indices=True
    )

    # 4. SMOTE uniquement sur train
    W_tr_bal, y_tr_bal, rebalance_stats = rebalance_windows(
        W_tr_raw, y_tr_win, dataset=dataset, seed=seed, fast_mode=fast_mode
    )

    # 5. Calibration des règles expertes sur fenêtres train pures uniquement
    W_tr_key = X_raw[i_tr][:, key_indices].astype(np.float32)[idx_tr_win]
    W_va_key = X_raw[i_va][:, key_indices].astype(np.float32)[idx_va_win]
    W_te_key = X_raw[i_te][:, key_indices].astype(np.float32)[idx_te_win]
    y_win_matrix = y_all[i_tr][idx_tr_win]
    pure_tr = (y_win_matrix == y_win_matrix[:, [-1]]).all(axis=1)

    t_rules_0 = time.time()
    rule_engine = ExpertRuleEngine(list(le.classes_), key_names, benign_idx)
    rule_engine.calibrate(W_tr_key, y_tr_win, pure_mask=pure_tr)
    rules_train_s = time.time() - t_rules_0

    # 6. Entraînement CNN-LSTM
    t_dl_0 = time.time()
    model = HybridDeepClassifier(
        kind="cnn_lstm",
        window=window,
        n_features=len(chosen_indices),
        n_classes=len(classes),
        epochs=epochs,
        seed=seed,
    ).fit(W_tr_bal, y_tr_bal, W_va, y_va)
    dl_train_s = time.time() - t_dl_0

    # 7. Apprentissage de la fusion sur validation uniquement
    model.warmup(W_va)
    P_dl_va = model.predict_proba(W_va)
    P_rules_va, cov_va, _, _, _, virt_va = rule_engine.infer(W_va_key)

    t_fus_0 = time.time()
    fusion = AdaptiveFusion(benign_idx, len(classes))
    fusion_opt = fusion.fit(P_dl_va, P_rules_va, cov_va, y_va, virt=virt_va)
    fusion_train_s = time.time() - t_fus_0

    # 8. Inférence et évaluation sur test indépendant
    t_inf_dl = time.time()
    P_dl_te = model.predict_proba(W_te)
    dl_infer_s = time.time() - t_inf_dl

    t_inf_r = time.time()
    P_rules_te, cov_te, w_te, rid_te, _, virt_te = rule_engine.infer(W_te_key)
    rules_infer_s = time.time() - t_inf_r

    t_inf_hyb = time.time()
    pred_hyb, _, _, _ = fusion.decide(P_dl_te, P_rules_te, cov_te, w_te, virt=virt_te)
    hyb_decide_s = time.time() - t_inf_hyb
    hyb_infer_s = dl_infer_s + rules_infer_s + hyb_decide_s

    pred_dl = P_dl_te.argmax(axis=1)
    pred_rules = np.where(cov_te == 1, P_rules_te.argmax(axis=1), benign_idx)
    if virt_te is not None:
        pred_rules = np.where((cov_te == 1) & virt_te, (benign_idx + 1) % P_rules_te.shape[1], pred_rules)

    comparison_df = compare_approaches(
        y_te, P_dl_te, P_rules_te, cov_te, w_te, fusion, benign_idx, virt=virt_te
    )
    n_te = max(len(W_te), 1)
    comparison_df["train_time_s"] = [
        round(dl_train_s, 3),
        round(rules_train_s, 3),
        round(dl_train_s + rules_train_s, 3),
        round(dl_train_s + rules_train_s + fusion_train_s, 3),
    ]
    comparison_df["infer_total_s"] = [
        round(dl_infer_s, 4),
        round(rules_infer_s, 4),
        round(dl_infer_s + rules_infer_s, 4),
        round(hyb_infer_s, 4),
    ]
    comparison_df["infer_ms_per_window"] = [
        round(1000.0 * dl_infer_s / n_te, 4),
        round(1000.0 * rules_infer_s / n_te, 4),
        round(1000.0 * (dl_infer_s + rules_infer_s) / n_te, 4),
        round(1000.0 * hyb_infer_s / n_te, 4),
    ]

    ds_out = os.path.join(output_dir, dataset)
    os.makedirs(ds_out, exist_ok=True)
    comparison_df.to_csv(os.path.join(ds_out, "comparison_summary.csv"))

    class_names = list(le.classes_)
    per_approach_preds = {
        "cnn_lstm": pred_dl,
        "rules": pred_rules,
        "hybrid": pred_hyb,
    }
    for key_name, yp in per_approach_preds.items():
        pc_df = compute_per_class_report(y_te, yp, class_names)
        pc_df.to_csv(os.path.join(ds_out, f"per_class_{key_name}.csv"))
        cm = compute_confusion_matrix(y_te, yp, len(class_names))
        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        cm_df.to_csv(os.path.join(ds_out, f"confusion_matrix_{key_name}.csv"))

    if not demo_synthetic and models_dir:
        artifacts = DatasetArtifacts(
            dataset=dataset,
            classes=class_names,
            benign_name=benign_name,
            benign_idx=benign_idx,
            window=window,
            cat_encoder=cat_encoder,
            scaler=scaler,
            chosen_indices=chosen_indices,
            chosen_features=chosen_features,
            key_names=key_names,
            key_indices=key_indices,
            is_synthetic=is_synthetic,
        )
        save_pipeline(
            PipelineBundle(artifacts=artifacts, model=model, rule_engine=rule_engine, fusion=fusion),
            os.path.join(models_dir, dataset),
        )
        fs_table.to_csv(os.path.join(models_dir, dataset, "feature_selection.csv"), index=False)

    far_decomp = decompose_far_reduction(
        y_te, P_dl_te, P_rules_te, cov_te, w_te, rid_te, fusion, benign_idx, virt=virt_te
    )
    summary = {
        "executed": True,
        "dataset": dataset,
        "synthetic_mode": is_synthetic,
        "seed": seed,
        "epochs": epochs,
        "backend": model.backend,
        "environment": collect_environment_metadata(),
        "audit": audit,
        "clean_stats": clean_stats,
        "split_rows": {"train": int(len(i_tr)), "val": int(len(i_va)), "test": int(len(i_te))},
        "windows": {"train_raw": int(len(W_tr_raw)), "train_bal": int(len(W_tr_bal)), "val": int(len(W_va)), "test": int(len(W_te))},
        "rebalance_stats": rebalance_stats,
        "timings_s": {
            "cnn_lstm_train_s": round(dl_train_s, 4),
            "rules_calibrate_s": round(rules_train_s, 4),
            "fusion_fit_s": round(fusion_train_s, 4),
            "cnn_lstm_infer_s": round(dl_infer_s, 4),
            "rules_infer_s": round(rules_infer_s, 4),
            "hybrid_infer_s": round(hyb_infer_s, 4),
            "total_duration_s": round(time.time() - t_total_0, 3),
        },
        "fusion_val_loss": round(float(fusion_opt.fun), 4),
        "rules_coverage_test_pct": round(float(100.0 * cov_te.mean()), 2),
        "far_decomposition_pct": far_decomp,
        "comparison": comparison_df.round(4).to_dict(orient="index"),
    }
    with open(os.path.join(ds_out, "phase6_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CyberGuard Phase 6 — Audit & Évaluation reproductible")
    parser.add_argument("--dataset", choices=["cicids", "unsw", "all"], default="all")
    parser.add_argument("--cicids_dir", default=EXPECTED_REAL_DIRS["cicids"])
    parser.add_argument("--unsw_dir", default=EXPECTED_REAL_DIRS["unsw"])
    parser.add_argument("--output_dir", default=os.path.join("reports", "phase6"))
    parser.add_argument("--audit_only", action="store_true", help="Vérifie uniquement la présence et l'intégrité des CSV")
    parser.add_argument("--epochs", type=int, default=int(DEFAULT_CFG["max_epochs"]))
    parser.add_argument("--seed", type=int, default=int(DEFAULT_CFG["seed"]))
    args = parser.parse_args()

    targets = ["cicids", "unsw"] if args.dataset == "all" else [args.dataset]
    dirs = {"cicids": args.cicids_dir, "unsw": args.unsw_dir}
    os.makedirs(args.output_dir, exist_ok=True)

    env_meta = collect_environment_metadata()
    with open(os.path.join(args.output_dir, "environment_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(env_meta, f, indent=2, ensure_ascii=False)

    for ds in targets:
        audit = audit_dataset_directory(ds, dirs[ds])
        with open(os.path.join(args.output_dir, f"audit_{ds}.json"), "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2, ensure_ascii=False)

        if not audit["available"]:
            print(f"[Phase 6][{ds.upper()}] ABSENT : {audit['message']}")
            continue

        print(
            f"[Phase 6][{ds.upper()}] CSV détectés : {audit['file_count']} fichier(s), "
            f"{audit['total_rows_raw']} lignes brutes."
        )
        if args.audit_only:
            continue

        summary = evaluate_dataset_protocol(
            dataset=ds,
            data_path=dirs[ds],
            output_dir=args.output_dir,
            epochs=args.epochs,
            seed=args.seed,
            demo_synthetic=False,
        )
        if summary.get("executed"):
            print(f"[Phase 6][{ds.upper()}] Évaluation terminée -> {os.path.join(args.output_dir, ds)}")


if __name__ == "__main__":
    main()
