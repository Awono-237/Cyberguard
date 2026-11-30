"""Orchestration réutilisable du moteur hybride CyberGuard (prête pour Streamlit)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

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
from cyberguard.evaluation import (
    compare_approaches,
    compute_confusion_matrix,
    compute_per_class_report,
    decompose_far_reduction,
)
from cyberguard.evaluation.metrics import compute_global_metrics, compute_roc_macro
from cyberguard.rules import AdaptiveFusion, ExpertRuleEngine


@dataclass
class PipelineBundle:
    """Conteneur des artefacts entraînés prêts pour l'analyse de nouveaux flux."""

    artifacts: DatasetArtifacts
    model: HybridDeepClassifier
    rule_engine: ExpertRuleEngine
    fusion: AdaptiveFusion


def save_pipeline(bundle: PipelineBundle, directory: str) -> None:
    """Sauvegarde l'ensemble des composants du moteur hybride dans directory."""
    os.makedirs(directory, exist_ok=True)
    bundle.artifacts.save(directory)
    bundle.model.save(directory)
    bundle.rule_engine.save(os.path.join(directory, "rules_calibrated.json"))
    bundle.fusion.save(os.path.join(directory, "fusion_params.json"))


def load_pipeline(directory: str) -> PipelineBundle:
    """Recharge tous les artefacts sauvegardés pour l'inférence (Streamlit / batch)."""
    artifacts = DatasetArtifacts.load(directory)
    model = HybridDeepClassifier.load(directory, kind="cnn_lstm")
    rule_engine = ExpertRuleEngine.load(os.path.join(directory, "rules_calibrated.json"))
    fusion = AdaptiveFusion.load(os.path.join(directory, "fusion_params.json"))
    return PipelineBundle(
        artifacts=artifacts,
        model=model,
        rule_engine=rule_engine,
        fusion=fusion,
    )


def analyze_dataframe(
    df_raw: pd.DataFrame,
    bundle: PipelineBundle,
) -> dict[str, Any]:
    """Analyse un DataFrame de flux réseau et retourne prédictions, scores et justifications."""
    cleaned_df, clean_stats = clean_flows(df_raw)
    if len(cleaned_df) < bundle.artifacts.window:
        raise ValueError(
            f"Nombre de flux valides ({len(cleaned_df)}) inférieur à la fenêtre ({bundle.artifacts.window})."
        )

    X_scaled, X_key_raw, groups = bundle.artifacts.prepare_features_for_inference(cleaned_df)
    window = bundle.artifacts.window

    y_true = None
    if "label" in cleaned_df.columns:
        valid_mask = cleaned_df["label"].isin(bundle.artifacts.classes).to_numpy()
        if valid_mask.all():
            y_true = bundle.artifacts.label_encoder.transform(cleaned_df["label"].to_numpy())

    W_X, W_y, win_idx = make_windows(X_scaled, y_true, window, groups=groups, return_indices=True)
    W_key = X_key_raw[win_idx]

    bundle.model.warmup(W_X)
    t0 = time.time()
    P_dl = bundle.model.predict_proba(W_X)
    dl_ms = 1000.0 * (time.time() - t0) / max(len(W_X), 1)

    t1 = time.time()
    P_rules, cov, wgt, rid, just, virt = bundle.rule_engine.infer(W_key)
    rules_ms = 1000.0 * (time.time() - t1) / max(len(W_key), 1)

    pred, S, alpha, status = bundle.fusion.decide(P_dl, P_rules, cov, wgt, virt=virt)

    classes = bundle.artifacts.classes
    records = pd.DataFrame({
        "window_end_row": win_idx[:, -1],
        "prediction": [classes[i] for i in pred],
        "statut": status,
        "confiance_hybride": np.round(S[np.arange(len(pred)), pred], 4),
        "confiance_dl": np.round(P_dl.max(axis=1), 4),
        "alpha": np.round(alpha, 3),
        "regle_declenchee": rid,
        "justification": just,
    })
    if W_y is not None:
        records["classe_reelle"] = [classes[i] for i in W_y]

    return {
        "clean_stats": clean_stats,
        "n_windows": int(len(W_X)),
        "latency_ms_per_window": {"cnn_lstm": dl_ms, "rules": rules_ms},
        "predictions_df": records,
        "y_true": W_y,
        "y_pred": pred,
        "P_dl": P_dl,
        "P_rules": P_rules,
        "S_hybride": S,
        "cov": cov,
        "wgt": wgt,
        "rid": rid,
        "virt": virt,
        "status": status,
    }


def train_and_evaluate(
    dataset: str = "cicids",
    data_path: str | None = None,
    demo: bool = True,
    n_demo: int = 36000,
    epochs: int = DEFAULT_CFG["max_epochs"],
    seed: int = DEFAULT_CFG["seed"],
    models_dir: str = "models",
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Entraîne le modèle hybride corrigé, sauvegarde les artefacts et évalue sur test indépendant."""
    t_start = time.time()
    set_global_seed(seed)

    raw_df, is_synthetic = load_dataset(
        dataset=dataset,
        data_path=None if demo and not data_path else data_path,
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

    # 1. Découpage par blocs de session (zéro fuite entre train, val et test)
    block_ids = assign_session_blocks(y_all, groups=groups_raw, block_size=max(window * 5, 50))
    i_tr, i_va, i_te = split_by_blocks(y_all, block_ids, split=DEFAULT_CFG["split"], seed=seed)

    # 2. Encodage catégoriel déterministe appris sur le train uniquement
    drop_cols = ["label"] + (["src_id"] if groups_raw is not None else [])
    X_features_df = cleaned_df.drop(columns=drop_cols)
    cat_encoder = DeterministicCategoricalEncoder().fit(X_features_df.iloc[i_tr])
    X_encoded_df = cat_encoder.transform(X_features_df)
    feature_columns = list(X_encoded_df.columns)
    X_raw = X_encoded_df.to_numpy(dtype=np.float64)

    # 3. Normalisation MinMax apprise sur le train uniquement (float32 pour limiter la RAM sur grands datasets)
    scaler = MinMaxScaler().fit(X_raw[i_tr])
    X_scaled_all = scaler.transform(X_raw).astype(np.float32)

    # 4. Sélection de caractéristiques sur le train uniquement
    n_keep_target = DEFAULT_CFG["n_features_cicids"] if dataset == "cicids" else DEFAULT_CFG["n_features_unsw"]
    n_keep = min(n_keep_target, X_scaled_all.shape[1])
    chosen_indices, fs_table = select_features(
        X_scaled_all[i_tr], y_all[i_tr], feature_columns, n_keep, seed=seed, fast_mode=fast_mode
    )
    chosen_features = [feature_columns[i] for i in chosen_indices]

    key_names, key_indices = resolve_key_columns(feature_columns, dataset, is_synthetic)
    artifacts = DatasetArtifacts(
        dataset=dataset,
        classes=list(le.classes_),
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

    # 5. Fenêtrage strictement intra-bloc avec conservation des indices exacts
    b_tr, b_va, b_te = block_ids[i_tr], block_ids[i_va], block_ids[i_te]
    W_tr_raw, y_tr_win, idx_tr_win = make_windows(
        X_scaled_all[i_tr][:, chosen_indices], y_all[i_tr], window, groups=b_tr, return_indices=True
    )
    W_va, y_va, idx_va_win = make_windows(
        X_scaled_all[i_va][:, chosen_indices], y_all[i_va], window, groups=b_va, return_indices=True
    )
    W_te, y_te, idx_te_win = make_windows(
        X_scaled_all[i_te][:, chosen_indices], y_all[i_te], window, groups=b_te, return_indices=True
    )

    # 6. Rééquilibrage (sous-échantillonnage + SMOTE) dans l'espace des fenêtres réelles
    W_tr_bal, y_tr_bal, rebalance_stats = rebalance_windows(
        W_tr_raw, y_tr_win, dataset=dataset, seed=seed, fast_mode=fast_mode
    )

    # 7. Calibration des règles expertes sur les fenêtres réelles non-SMOTE et pure_tr EXACT
    W_tr_key = X_raw[i_tr][:, key_indices].astype(np.float32)[idx_tr_win]
    W_va_key = X_raw[i_va][:, key_indices].astype(np.float32)[idx_va_win]
    W_te_key = X_raw[i_te][:, key_indices].astype(np.float32)[idx_te_win]

    y_win_matrix = y_all[i_tr][idx_tr_win]
    pure_tr = (y_win_matrix == y_win_matrix[:, [-1]]).all(axis=1)

    rule_engine = ExpertRuleEngine(list(le.classes_), key_names, benign_idx)
    rule_engine.calibrate(W_tr_key, y_tr_win, pure_mask=pure_tr)

    # 8. Entraînement CNN-LSTM
    model = HybridDeepClassifier(
        kind="cnn_lstm",
        window=window,
        n_features=len(chosen_indices),
        n_classes=len(classes),
        epochs=epochs,
        seed=seed,
    ).fit(W_tr_bal, y_tr_bal, W_va, y_va)

    # 9. Inférence validation & apprentissage de la fusion adaptative
    model.warmup(W_va)
    P_dl_va = model.predict_proba(W_va)
    P_rules_va, cov_va, _, _, _, virt_va = rule_engine.infer(W_va_key)

    fusion = AdaptiveFusion(benign_idx, len(classes))
    fusion_opt = fusion.fit(P_dl_va, P_rules_va, cov_va, y_va, virt=virt_va)

    # 10. Évaluation indépendante sur le test
    t_inf = time.time()
    P_dl_te = model.predict_proba(W_te)
    dl_ms = 1000.0 * (time.time() - t_inf) / max(len(W_te), 1)

    t_r = time.time()
    P_rules_te, cov_te, w_te, rid_te, just_te, virt_te = rule_engine.infer(W_te_key)
    rules_ms = 1000.0 * (time.time() - t_r) / max(len(W_te_key), 1)

    comparison_df = compare_approaches(
        y_te, P_dl_te, P_rules_te, cov_te, w_te, fusion, benign_idx, virt=virt_te
    )

    pred_hyb, S_hyb, alpha_te, status_te = fusion.decide(
        P_dl_te, P_rules_te, cov_te, w_te, virt=virt_te
    )
    per_class_df = compute_per_class_report(y_te, pred_hyb, list(le.classes_))
    conf_mat = compute_confusion_matrix(y_te, pred_hyb, len(classes))
    far_decomp = decompose_far_reduction(
        y_te, P_dl_te, P_rules_te, cov_te, w_te, rid_te, fusion, benign_idx, virt=virt_te
    )

    # Baseline ML rapide (Random Forest sur le dernier flux des fenêtres d'entraînement)
    rf_metrics: dict[str, Any] | None = None
    rf_probs: np.ndarray | None = None
    try:
        n_rf_max = min(len(W_tr_bal), 80000)
        rf_idx = np.random.RandomState(seed).choice(len(W_tr_bal), n_rf_max, replace=False)
        rf_clf = RandomForestClassifier(
            n_estimators=80, max_depth=18, n_jobs=-1, random_state=seed
        ).fit(W_tr_bal[rf_idx, -1, :], y_tr_bal[rf_idx])
        P_rf_raw = rf_clf.predict_proba(W_te[:, -1, :])
        rf_probs = np.zeros((len(W_te), len(classes)), dtype=np.float64)
        rf_probs[:, rf_clf.classes_] = P_rf_raw
        rf_metrics = compute_global_metrics(y_te, rf_probs.argmax(axis=1), benign_idx)
        _, _, rf_auc = compute_roc_macro(y_te, rf_probs, len(classes))
        rf_metrics["AUC_macro"] = rf_auc
    except Exception:
        rf_metrics = None
        rf_probs = None

    # Courbes ROC macro pour affichage Matplotlib sur le dashboard
    P_fixed_te = 0.5 * P_dl_te + 0.5 * P_rules_te
    roc_sources: dict[str, np.ndarray] = {
        "Hybride (CNN-LSTM + Règles)": S_hyb,
        "CNN-LSTM seul": P_dl_te,
        "Fusion fixe (alpha=0.5)": P_fixed_te,
        "Règles expertes seules": P_rules_te,
    }
    if rf_probs is not None:
        roc_sources["Random Forest"] = rf_probs

    roc_payload: dict[str, dict[str, Any]] = {}
    for label_roc, probs_roc in roc_sources.items():
        grid_r, tpr_r, auc_r = compute_roc_macro(y_te, probs_roc, len(classes))
        step = max(1, len(grid_r) // 100)
        roc_payload[label_roc] = {
            "fpr": [round(float(x), 4) for x in grid_r[::step]] + ([1.0] if grid_r[-1] != grid_r[::step][-1] else []),
            "tpr": [round(float(x), 4) for x in tpr_r[::step]] + ([1.0] if grid_r[-1] != grid_r[::step][-1] else []),
            "auc": round(float(auc_r), 4),
        }

    # 11. Sauvegarde de tous les artefacts dans models/<dataset>/
    save_dir = os.path.join(models_dir, dataset)
    bundle = PipelineBundle(
        artifacts=artifacts,
        model=model,
        rule_engine=rule_engine,
        fusion=fusion,
    )
    save_pipeline(bundle, save_dir)
    fs_table.to_csv(os.path.join(save_dir, "feature_selection.csv"), index=False)
    comparison_df.to_csv(os.path.join(save_dir, "evaluation_comparison.csv"))
    per_class_df.to_csv(os.path.join(save_dir, "evaluation_per_class.csv"))
    pd.DataFrame(conf_mat, index=list(le.classes_), columns=list(le.classes_)).to_csv(
        os.path.join(save_dir, "evaluation_confusion_matrix_hybrid.csv")
    )
    with open(os.path.join(save_dir, "evaluation_roc_curves.json"), "w", encoding="utf-8") as f:
        json.dump(roc_payload, f, indent=2, ensure_ascii=False)

    raw_counts_vc = cleaned_df["label"].value_counts().to_dict()
    raw_class_counts = {str(k): int(v) for k, v in sorted(raw_counts_vc.items(), key=lambda kv: -kv[1])}

    report_summary = {
        "dataset": dataset,
        "synthetic_mode": is_synthetic,
        "backend": model.backend,
        "seed": seed,
        "window": window,
        "clean_stats": clean_stats,
        "raw_class_counts": raw_class_counts,
        "split_rows": {"train": int(len(i_tr)), "val": int(len(i_va)), "test": int(len(i_te))},
        "windows": {"train_raw": int(len(W_tr_raw)), "train_bal": int(len(W_tr_bal)), "val": int(len(W_va)), "test": int(len(W_te))},
        "pure_tr_ratio": float(pure_tr.mean()),
        "rebalance_stats": rebalance_stats,
        "n_features_selected": len(chosen_features),
        "rules_calibrated": [r["id"] for r in rule_engine.rules],
        "rules_coverage_test_pct": round(float(100.0 * cov_te.mean()), 2),
        "fusion_beta": [round(float(b), 4) for b in fusion.beta],
        "fusion_val_loss": round(float(fusion_opt.fun), 4),
        "latency_ms_per_window": {"cnn_lstm": round(dl_ms, 4), "rules": round(rules_ms, 4)},
        "far_decomposition_pct": far_decomp,
        "comparison": comparison_df.round(4).to_dict(orient="index"),
        "rf_baseline": {k: round(float(v), 4) for k, v in rf_metrics.items()} if rf_metrics else None,
        "artifacts_dir": os.path.abspath(save_dir),
        "duration_s": round(time.time() - t_start, 2),
    }
    with open(os.path.join(save_dir, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(report_summary, f, indent=2, ensure_ascii=False)

    return {
        "summary": report_summary,
        "comparison_df": comparison_df,
        "per_class_df": per_class_df,
        "confusion_matrix": conf_mat,
        "bundle": bundle,
    }


def main() -> None:
    """Point d'entrée CLI pour entraîner, sauvegarder et évaluer le moteur hybride."""
    import argparse

    parser = argparse.ArgumentParser(description="CyberGuard Phase 2 — Entraînement & Évaluation")
    parser.add_argument("--dataset", choices=["cicids", "unsw"], default="cicids")
    parser.add_argument("--data_path", default=None, help="Dossier CSV réel (optionnel)")
    parser.add_argument("--demo", action="store_true", help="Utilise le jeu synthétique isolé")
    parser.add_argument("--n_demo", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    res = train_and_evaluate(
        dataset=args.dataset,
        data_path=args.data_path,
        demo=args.demo or not args.data_path,
        n_demo=args.n_demo,
        epochs=args.epochs,
        seed=args.seed,
        models_dir=args.models_dir,
        fast_mode=args.fast,
    )
    print(f"[CyberGuard] Backend : {res['summary']['backend']} | Duree : {res['summary']['duration_s']}s")
    print("\n=== Comparaison CNN-LSTM seul / Règles seules / Hybride ===")
    print(res["comparison_df"].round(2).to_string())
    print("\n=== Performances par classe (Hybride) ===")
    print(res["per_class_df"].round(2).to_string())


if __name__ == "__main__":
    main()
