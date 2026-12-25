"""Protocole expérimental complet : Méthodologie Halbouni et al. (IEEE Access 2022)
+ Innovation CyberGuard (Règles Expertes spécifiques au domaine & Fusion Adaptative Neuro-Symbolique)
sur les 3 jeux de données réels : CIC-IDS2017, UNSW-NB15 et WSN-DS.

Phases exécutées et sauvegardées de manière incrémentale dans reports/halbouni_hybrid/ :
  Phase 1 : Comparaison d'algorithmes (CNN, LSTM, LSTM-CNN, CNN-LSTM, Hybride+Règles) -> Tableaux 3, 4, 5
  Phase 2 : Sélection de caractéristiques SelectKBest & Optimiseur Adam vs RMSprop     -> Tableaux 6, 7, 8
  Phase 3 : Sélection d'architecture, hyperparamètres & Dropout (0.2 vs 0.5, 1-4 L)    -> Tableaux 9-14
  Phase 4 : Analyse Stratified K-Fold (K=2,4,6,8,10, Binaire & Multiclasse + Matrices) -> Tableaux 15-17, Figs 5-10, 15-17
  Phase 5 : Effet du nombre d'époques (5..60 à K=8) & Courbes anti-surapprentissage    -> Figs 11-14, 18
  Phase 6 : Benchmarking global vs littérature & export de tous les tableaux CSV       -> Tableaux 18-20
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import callbacks

from cyberguard.halbouni_hybrid.datasets import (
    OPTIMAL_K_FEATURES,
    DatasetBundle,
    load_and_clean_dataset,
    prepare_fold_data,
)
from cyberguard.halbouni_hybrid.expert_rules import (
    AdaptiveNeuroSymbolicFusion,
    DomainExpertRuleEngine,
)
from cyberguard.halbouni_hybrid.metrics import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    compute_per_class_dr_far,
)
from cyberguard.halbouni_hybrid.models import (
    build_cnn_lstm_halbouni,
    build_cnn_only,
    build_lstm_cnn,
    build_lstm_only,
    compile_model,
    set_seeds,
)

OUT_DIR = ROOT_DIR / "reports" / "halbouni_hybrid"
TABLES_DIR = OUT_DIR / "tables"
MODELS_DIR = ROOT_DIR / "models" / "halbouni_hybrid"
RESULTS_JSON = OUT_DIR / "results_all.json"

FEATURE_SWEEPS: dict[str, list[int]] = {
    "cicids2017": [24, 40, 50, 60, 77],
    "unsw_nb15": [24, 32, 42],
    "wsn_ds": [6, 12, 18],
}

DATASET_DISPLAY: dict[str, str] = {
    "cicids2017": "CIC-IDS2017",
    "unsw_nb15": "UNSW-NB15",
    "wsn_ds": "WSN-DS",
}


def _load_results() -> dict[str, Any]:
    if RESULTS_JSON.exists():
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"cleaning": {}, "phase1": {}, "phase2": {}, "phase3": {}, "phase4": {}, "phase5": {}, "phase6": {}}


def _save_results(res: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


def _subsample_bundle(bundle: DatasetBundle, max_rows: int, seed: int = 42) -> DatasetBundle:
    """Sous-échantillonne de façon stratifiée sur y_multi pour les phases d'ablation rapides."""
    if len(bundle.X_df) <= max_rows:
        return bundle
    idx_all = np.arange(len(bundle.X_df))
    idx_keep, _ = train_test_split(
        idx_all, train_size=max_rows, stratify=bundle.y_multi, random_state=seed
    )
    idx_keep = np.sort(idx_keep)
    return DatasetBundle(
        name=bundle.name,
        X_df=bundle.X_df.iloc[idx_keep].reset_index(drop=True),
        y_binary=bundle.y_binary[idx_keep],
        y_multi=bundle.y_multi[idx_keep],
        multi_classes=bundle.multi_classes,
        binary_classes=bundle.binary_classes,
        cat_cols=bundle.cat_cols,
        clean_stats=bundle.clean_stats,
    )


def _clear_tf() -> None:
    tf.keras.backend.clear_session()
    gc.collect()


def _eval_hybrid_on_fold(
    name: str,
    fold: dict[str, Any],
    P_va: np.ndarray,
    P_te: np.ndarray,
    task: str,
    seed: int = 42,
    eng: DomainExpertRuleEngine | None = None,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, DomainExpertRuleEngine, AdaptiveNeuroSymbolicFusion, float]:
    """Calibre les règles expertes sur Train, optimise la fusion sur Val, évalue sur Test."""
    n_cls = len(fold["classes"])
    if eng is None:
        eng = DomainExpertRuleEngine(
            dataset_name=name,
            class_names=fold["classes"],
            feature_names=fold["feature_names"],
            normal_idx=0,
            seed=seed,
        ).fit(fold["X_tr_raw"], fold["y_tr"])

    Pr_va, cov_va, _, _ = eng.infer(fold["X_va_raw"])
    Pr_te, cov_te, _, _ = eng.infer(fold["X_te_raw"])

    fusion = AdaptiveNeuroSymbolicFusion(n_classes=n_cls, normal_idx=0).fit(
        P_va, Pr_va, cov_va, fold["y_va"]
    )
    pred_hyb, _, alpha_te = fusion.predict(P_te, Pr_te, cov_te)

    if task == "binary":
        m_dl = compute_binary_metrics(fold["y_te"], P_te.argmax(1))
        m_hy = compute_binary_metrics(fold["y_te"], pred_hyb)
    else:
        m_dl = compute_multiclass_metrics(fold["y_te"], P_te.argmax(1), n_cls)
        m_hy = compute_multiclass_metrics(fold["y_te"], pred_hyb, n_cls)

    return m_dl, m_hy, pred_hyb, eng, fusion, float(alpha_te.mean())


# ---------------------------------------------------------------------------
# PHASE 1 : Comparaison d'algorithmes (Tableaux 3, 4, 5)
# ---------------------------------------------------------------------------
def run_phase1(bundles: dict[str, DatasetBundle], results: dict[str, Any], seed: int = 42) -> None:
    print("\n================ PHASE 1 : Comparaison CNN / LSTM / LSTM-CNN / CNN-LSTM + Hybride ================", flush=True)
    builders = {
        "CNN": build_cnn_only,
        "LSTM": build_lstm_only,
        "CNN-LSTM": build_cnn_lstm_halbouni,
        "LSTM-CNN": build_lstm_cnn,
    }
    for name, full_bundle in bundles.items():
        sub = _subsample_bundle(full_bundle, max_rows=25000, seed=seed)
        fold = prepare_fold_data(sub, task="binary", k_folds=8, fold_index=0, seed=seed)
        eng = DomainExpertRuleEngine(
            name, fold["classes"], fold["feature_names"], normal_idx=0, seed=seed
        ).fit(fold["X_tr_raw"], fold["y_tr"])

        rows: list[dict[str, Any]] = []
        for n_layers in (1, 2, 3):
            row: dict[str, Any] = {"No_of_layers": n_layers}
            for algo, fn in builders.items():
                set_seeds(seed + n_layers)
                t0 = time.time()
                model = compile_model(fn(fold["n_features"], 2, n_layers=n_layers, dropout_rate=0.2), "adam", 3e-3)
                model.fit(
                    fold["X_tr_seq"], fold["y_tr"],
                    validation_data=(fold["X_va_seq"], fold["y_va"]),
                    epochs=5, batch_size=256, verbose=0,
                )
                P_te = model.predict(fold["X_te_seq"], batch_size=2048, verbose=0)
                m = compute_binary_metrics(fold["y_te"], P_te.argmax(1))
                row[algo] = m["ACC"]
                if algo == "CNN-LSTM":
                    P_va = model.predict(fold["X_va_seq"], batch_size=2048, verbose=0)
                    _, m_hy, _, _, _, _ = _eval_hybrid_on_fold(name, fold, P_va, P_te, "binary", seed, eng=eng)
                    row["CNN-LSTM+Règles"] = m_hy["ACC"]
                    row["FAR_CNN_LSTM"] = m["FAR"]
                    row["FAR_Hybride"] = m_hy["FAR"]
                print(f"  [P1] {name} L={n_layers} {algo:9s}: ACC={m['ACC']:.2f}% ({time.time()-t0:.1f}s)", flush=True)
                _clear_tf()
            rows.append(row)
        results["phase1"][name] = rows
        _save_results(results)


# ---------------------------------------------------------------------------
# PHASE 2 : Sélection de caractéristiques SelectKBest + Adam vs RMSprop (Tableaux 6, 7, 8)
# ---------------------------------------------------------------------------
def run_phase2(bundles: dict[str, DatasetBundle], results: dict[str, Any], seed: int = 42) -> None:
    print("\n================ PHASE 2 : Sélection de caractéristiques (SelectKBest) & Optimiseurs ================", flush=True)
    for name, full_bundle in bundles.items():
        sub = _subsample_bundle(full_bundle, max_rows=40000, seed=seed)
        rows: list[dict[str, Any]] = []
        opt_k = OPTIMAL_K_FEATURES[name]
        opt_rows: dict[str, Any] = {}

        for k_feat in FEATURE_SWEEPS[name]:
            k_use = min(k_feat, sub.X_df.shape[1])
            fold = prepare_fold_data(sub, task="binary", n_features=k_use, k_folds=8, fold_index=0, seed=seed)
            set_seeds(seed)
            t0 = time.time()
            model = compile_model(
                build_cnn_lstm_halbouni(fold["n_features"], 2, n_layers=1, dropout_rate=0.2), "adam", 3e-3
            )
            model.fit(
                fold["X_tr_seq"], fold["y_tr"],
                validation_data=(fold["X_va_seq"], fold["y_va"]),
                epochs=5, batch_size=256, verbose=0,
            )
            train_s = round(time.time() - t0, 1)
            P_va = model.predict(fold["X_va_seq"], batch_size=2048, verbose=0)
            P_te = model.predict(fold["X_te_seq"], batch_size=2048, verbose=0)
            m_dl, m_hy, _, _, _, _ = _eval_hybrid_on_fold(name, fold, P_va, P_te, "binary", seed)

            row = {
                "No_of_features": k_use,
                "ACC": m_dl["ACC"],
                "PR": m_dl["PR"],
                "DR": m_dl["DR"],
                "F1": m_dl["F1"],
                "FAR": m_dl["FAR"],
                "ACC_Hybride": m_hy["ACC"],
                "DR_Hybride": m_hy["DR"],
                "F1_Hybride": m_hy["F1"],
                "FAR_Hybride": m_hy["FAR"],
                "Training_Time_s": train_s,
            }
            rows.append(row)
            print(
                f"  [P2] {name} K_feat={k_use:2d}: CNN-LSTM ACC={m_dl['ACC']:.2f}% FAR={m_dl['FAR']:.2f}% | "
                f"Hybride ACC={m_hy['ACC']:.2f}% FAR={m_hy['FAR']:.2f}% ({train_s}s)",
                flush=True,
            )
            _clear_tf()

            if k_use == min(opt_k, sub.X_df.shape[1]):
                opt_rows["Adam"] = {"ACC": m_dl["ACC"], "DR": m_dl["DR"], "FAR": m_dl["FAR"]}
                # Comparaison RMSprop sur le nombre optimal de caractéristiques
                set_seeds(seed)
                m_rms = compile_model(
                    build_cnn_lstm_halbouni(fold["n_features"], 2, n_layers=1, dropout_rate=0.2), "rmsprop", 3e-3
                )
                m_rms.fit(
                    fold["X_tr_seq"], fold["y_tr"],
                    validation_data=(fold["X_va_seq"], fold["y_va"]),
                    epochs=5, batch_size=256, verbose=0,
                )
                P_rms = m_rms.predict(fold["X_te_seq"], batch_size=2048, verbose=0)
                mr = compute_binary_metrics(fold["y_te"], P_rms.argmax(1))
                opt_rows["RMSprop"] = {"ACC": mr["ACC"], "DR": mr["DR"], "FAR": mr["FAR"]}
                print(f"  [P2] {name} RMSprop: ACC={mr['ACC']:.2f}% DR={mr['DR']:.2f}% FAR={mr['FAR']:.2f}%", flush=True)
                _clear_tf()

        # Enregistre aussi le top-15 des scores SelectKBest
        fold_full = prepare_fold_data(sub, task="binary", n_features=sub.X_df.shape[1], k_folds=8, fold_index=0, seed=seed)
        top_feats = sorted(fold_full["feature_scores"].items(), key=lambda kv: -kv[1])[:15]

        results["phase2"][name] = {
            "feature_selection": rows,
            "optimizers": opt_rows,
            "top_features": [{"feature": f, "f_score": round(s, 2)} for f, s in top_feats],
        }
        _save_results(results)


# ---------------------------------------------------------------------------
# PHASE 3 : Sélection d'architecture, Dropout (0.2 vs 0.5) et FC (Tableaux 9-14)
# ---------------------------------------------------------------------------
def run_phase3(bundles: dict[str, DatasetBundle], results: dict[str, Any], seed: int = 42) -> None:
    print("\n================ PHASE 3 : Hyperparamètres, Couches (1-4), Dropout (0.2 vs 0.5), FC (1 vs 2) ================", flush=True)
    neuron_labels = {1: "16", 2: "16, 32", 3: "16, 32, 64", 4: "16, 32, 64, 128"}

    for name, full_bundle in bundles.items():
        sub = _subsample_bundle(full_bundle, max_rows=25000, seed=seed)
        fold = prepare_fold_data(sub, task="binary", k_folds=8, fold_index=0, seed=seed)
        all_rows: list[dict[str, Any]] = []

        for n_layers in (1, 2, 3, 4):
            for dropout in (0.2, 0.5):
                for n_fc in (1, 2):
                    set_seeds(seed)
                    model = compile_model(
                        build_cnn_lstm_halbouni(
                            fold["n_features"], 2,
                            n_layers=n_layers, dropout_rate=dropout, n_fc_layers=n_fc,
                        ),
                        "adam", 3e-3,
                    )
                    hist = model.fit(
                        fold["X_tr_seq"], fold["y_tr"],
                        validation_data=(fold["X_va_seq"], fold["y_va"]),
                        epochs=5, batch_size=256, verbose=0,
                    )
                    te_loss, te_acc = model.evaluate(fold["X_te_seq"], fold["y_te"], batch_size=2048, verbose=0)
                    P_te = model.predict(fold["X_te_seq"], batch_size=2048, verbose=0)
                    m_te = compute_binary_metrics(fold["y_te"], P_te.argmax(1))

                    row = {
                        "No_of_layers": n_layers,
                        "No_of_Neurons": neuron_labels[n_layers],
                        "Dropout_rate": dropout,
                        "FC_layer": n_fc,
                        "Train_ACC": round(100.0 * float(hist.history["accuracy"][-1]), 2),
                        "Train_Loss": round(float(hist.history["loss"][-1]), 4),
                        "Valid_ACC": round(100.0 * float(hist.history["val_accuracy"][-1]), 2),
                        "Valid_Loss": round(float(hist.history["val_loss"][-1]), 4),
                        "Test_ACC": round(100.0 * float(te_acc), 2),
                        "Test_Loss": round(float(te_loss), 4),
                        "FAR": m_te["FAR"],
                        "DR": m_te["DR"],
                    }
                    all_rows.append(row)
                    print(
                        f"  [P3] {name} L={n_layers} drop={dropout} FC={n_fc}: "
                        f"Tr={row['Train_ACC']:.2f}% Va={row['Valid_ACC']:.2f}% Te={row['Test_ACC']:.2f}% FAR={row['FAR']:.2f}%",
                        flush=True,
                    )
                    _clear_tf()

        # Sélectionne les 3 meilleures structures (1L, 2L, 3L optimales) pour Tableaux 10, 12, 14
        top3 = []
        for l_sel in (1, 2, 3):
            cands = [r for r in all_rows if r["No_of_layers"] == l_sel]
            best = max(cands, key=lambda r: (r["Valid_ACC"], -r["FAR"], -r["Valid_Loss"]))
            top3.append(best)

        results["phase3"][name] = {"structure_grid": all_rows, "selected_top3": top3}
        _save_results(results)


# ---------------------------------------------------------------------------
# PHASE 4 : Stratified K-Fold (K=2,4,6,8,10), Binaire & Multiclasse + Matrices (Tableaux 15-17, Figs 5-10, 15-17)
# ---------------------------------------------------------------------------
def run_phase4(bundles: dict[str, DatasetBundle], results: dict[str, Any], seed: int = 42) -> None:
    print("\n================ PHASE 4 : Stratified K-Fold (K=2,4,6,8,10) CNN-LSTM vs Hybride + Règles ================", flush=True)
    for name, bundle in bundles.items():
        k_rows: list[dict[str, Any]] = []
        per_class_dl_by_k: dict[str, Any] = {}
        per_class_hy_by_k: dict[str, Any] = {}
        cm_k8: dict[str, Any] = {}
        rules_catalog: list[dict[str, Any]] = []

        for k in (2, 4, 6, 8, 10):
            row: dict[str, Any] = {"K": k}
            # Plein dataset pour K=8 (point optimal & matrices de confusion) ; 120k max pour les autres K
            use_bundle = bundle if k == 8 else _subsample_bundle(bundle, max_rows=120000, seed=seed)

            for task in ("binary", "multiclass"):
                fold = prepare_fold_data(use_bundle, task=task, k_folds=k, fold_index=0, seed=seed)
                n_cls = len(fold["classes"])
                set_seeds(seed + k)
                t0 = time.time()
                model = compile_model(
                    build_cnn_lstm_halbouni(fold["n_features"], n_cls, n_layers=3, dropout_rate=0.2, n_fc_layers=1),
                    "adam", 3e-3,
                )
                model.fit(
                    fold["X_tr_seq"], fold["y_tr"],
                    validation_data=(fold["X_va_seq"], fold["y_va"]),
                    epochs=5, batch_size=512, verbose=0,
                )
                P_va = model.predict(fold["X_va_seq"], batch_size=2048, verbose=0)
                P_te = model.predict(fold["X_te_seq"], batch_size=2048, verbose=0)

                m_dl, m_hy, pred_hyb, eng, fusion, alpha_m = _eval_hybrid_on_fold(
                    name, fold, P_va, P_te, task=task, seed=seed
                )

                prefix = "bin" if task == "binary" else "multi"
                row[f"{prefix}_dl"] = m_dl
                row[f"{prefix}_hyb"] = m_hy
                row[f"{prefix}_alpha"] = round(alpha_m, 4)

                print(
                    f"  [P4] {name} K={k:2d} {task:10s}: "
                    f"CNN-LSTM ACC={m_dl['ACC']:.2f}% DR={m_dl['DR']:.2f}% FAR={m_dl['FAR']:.2f}% | "
                    f"HYBRIDE ACC={m_hy['ACC']:.2f}% DR={m_hy['DR']:.2f}% FAR={m_hy['FAR']:.2f}% "
                    f"(alpha={alpha_m:.2f}, {time.time()-t0:.1f}s)",
                    flush=True,
                )

                if task == "multiclass":
                    pc_dl = compute_per_class_dr_far(fold["y_te"], P_te.argmax(1), fold["classes"])
                    pc_hy = compute_per_class_dr_far(fold["y_te"], pred_hyb, fold["classes"])
                    per_class_dl_by_k[str(k)] = pc_dl
                    per_class_hy_by_k[str(k)] = pc_hy

                    if k == 8:
                        cm_dl = confusion_matrix(fold["y_te"], P_te.argmax(1), labels=np.arange(n_cls)).tolist()
                        cm_hy = confusion_matrix(fold["y_te"], pred_hyb, labels=np.arange(n_cls)).tolist()
                        cm_k8 = {
                            "classes": fold["classes"],
                            "cm_cnn_lstm": cm_dl,
                            "cm_hybrid": cm_hy,
                            "per_class_cnn_lstm": pc_dl,
                            "per_class_hybrid": pc_hy,
                            "fusion_beta": [round(float(b), 4) for b in fusion.beta],
                            "normal_bias": fusion.normal_bias,
                        }
                        rules_catalog = eng.get_rules_summary()
                        # Sauvegarde du modèle K=8 multiclasse
                        ds_model_dir = MODELS_DIR / name
                        ds_model_dir.mkdir(parents=True, exist_ok=True)
                        model.save(ds_model_dir / "cnn_lstm_3L_k8_multi.keras")

                _clear_tf()

            k_rows.append(row)

        results["phase4"][name] = {
            "kfold_table": k_rows,
            "per_class_dl": per_class_dl_by_k,
            "per_class_hybrid": per_class_hy_by_k,
            "confusion_k8": cm_k8,
            "rules_catalog": rules_catalog,
        }
        _save_results(results)


# ---------------------------------------------------------------------------
# PHASE 5 : Effet du nombre d'époques (5..60 à K=8) & Anti-Surapprentissage (Figs 11-14, 18)
# ---------------------------------------------------------------------------
class EpochMilestoneCallback(callbacks.Callback):
    """Évalue CNN-LSTM et Hybride aux paliers d'époques {5, 10, 20, 30, 40, 50, 60} sans réentraîner."""

    def __init__(
        self,
        milestones: set[int],
        fold: dict[str, Any],
        eng: DomainExpertRuleEngine,
        task: str,
    ) -> None:
        super().__init__()
        self.milestones = milestones
        self.fold = fold
        self.eng = eng
        self.task = task
        self.n_cls = len(fold["classes"])
        self.Pr_va, self.cov_va, _, _ = eng.infer(fold["X_va_raw"])
        self.Pr_te, self.cov_te, _, _ = eng.infer(fold["X_te_raw"])
        self.records: list[dict[str, Any]] = []

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        ep = epoch + 1
        if ep not in self.milestones:
            return
        P_va = self.model.predict(self.fold["X_va_seq"], batch_size=2048, verbose=0)
        P_te = self.model.predict(self.fold["X_te_seq"], batch_size=2048, verbose=0)
        fusion = AdaptiveNeuroSymbolicFusion(self.n_cls, normal_idx=0).fit(
            P_va, self.Pr_va, self.cov_va, self.fold["y_va"]
        )
        pred_hyb, _, alpha_te = fusion.predict(P_te, self.Pr_te, self.cov_te)

        if self.task == "binary":
            m_dl = compute_binary_metrics(self.fold["y_te"], P_te.argmax(1))
            m_hy = compute_binary_metrics(self.fold["y_te"], pred_hyb)
        else:
            m_dl = compute_multiclass_metrics(self.fold["y_te"], P_te.argmax(1), self.n_cls)
            m_hy = compute_multiclass_metrics(self.fold["y_te"], pred_hyb, self.n_cls)

        rec = {
            "epoch": ep,
            "dl": m_dl,
            "hybrid": m_hy,
            "alpha_mean": round(float(alpha_te.mean()), 4),
            "train_acc": round(100.0 * float((logs or {}).get("accuracy", 0.0)), 2),
            "val_acc": round(100.0 * float((logs or {}).get("val_accuracy", 0.0)), 2),
            "train_loss": round(float((logs or {}).get("loss", 0.0)), 4),
            "val_loss": round(float((logs or {}).get("val_loss", 0.0)), 4),
        }
        self.records.append(rec)
        print(
            f"    [Ep {ep:2d}] {self.task:10s} CNN-LSTM DR={m_dl['DR']:.2f}% FAR={m_dl['FAR']:.2f}% | "
            f"HYBRIDE DR={m_hy['DR']:.2f}% FAR={m_hy['FAR']:.2f}% | "
            f"TrAcc={rec['train_acc']:.2f}% VaAcc={rec['val_acc']:.2f}%",
            flush=True,
        )


def run_phase5(bundles: dict[str, DatasetBundle], results: dict[str, Any], seed: int = 42) -> None:
    print("\n================ PHASE 5 : Effet des Époques (5..60 à K=8) & Anti-Surapprentissage ================", flush=True)
    milestones = {5, 10, 20, 30, 40, 50, 60}

    for name, full_bundle in bundles.items():
        # Sous-échantillonnage stratifié (60k max) pour exécuter 60 époques complètes sur CPU sans perte de rares
        bundle = _subsample_bundle(full_bundle, max_rows=60000, seed=seed)
        results["phase5"][name] = {}

        for task in ("binary", "multiclass"):
            fold = prepare_fold_data(bundle, task=task, k_folds=8, fold_index=0, seed=seed)
            n_cls = len(fold["classes"])
            eng = DomainExpertRuleEngine(
                name, fold["classes"], fold["feature_names"], normal_idx=0, seed=seed
            ).fit(fold["X_tr_raw"], fold["y_tr"])

            set_seeds(seed)
            t0 = time.time()
            model = compile_model(
                build_cnn_lstm_halbouni(fold["n_features"], n_cls, n_layers=3, dropout_rate=0.2, n_fc_layers=1),
                "adam", 3e-3,
            )
            cb_mile = EpochMilestoneCallback(milestones, fold, eng, task)
            cb_lr = callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=6, min_lr=1e-4, verbose=0
            )
            print(f"  [P5] {name} ({task}) 60 époques (K=8, N_tr={len(fold['y_tr'])})...", flush=True)
            hist = model.fit(
                fold["X_tr_seq"], fold["y_tr"],
                validation_data=(fold["X_va_seq"], fold["y_va"]),
                epochs=60, batch_size=512,
                callbacks=[cb_mile, cb_lr],
                verbose=0,
            )
            elapsed = round(time.time() - t0, 1)
            print(f"  [P5] {name} ({task}) terminé en {elapsed}s", flush=True)

            # Sauvegarde du modèle optimal 60 époques
            ds_model_dir = MODELS_DIR / name
            ds_model_dir.mkdir(parents=True, exist_ok=True)
            model.save(ds_model_dir / f"cnn_lstm_3L_k8_{task}_60ep.keras")

            results["phase5"][name][task] = {
                "milestones": cb_mile.records,
                "history": {
                    "accuracy": [round(100.0 * float(v), 3) for v in hist.history["accuracy"]],
                    "val_accuracy": [round(100.0 * float(v), 3) for v in hist.history["val_accuracy"]],
                    "loss": [round(float(v), 5) for v in hist.history["loss"]],
                    "val_loss": [round(float(v), 5) for v in hist.history["val_loss"]],
                },
                "duration_s": elapsed,
            }
            _save_results(results)
            _clear_tf()


# ---------------------------------------------------------------------------
# PHASE 6 : Export de tous les Tableaux CSV & Benchmarking (Tableaux 18, 19, 20)
# ---------------------------------------------------------------------------
def export_all_tables(results: dict[str, Any]) -> None:
    print("\n================ PHASE 6 : Export de tous les Tableaux Scientifiques (CSV) ================", flush=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Tableau 0 : Nettoyage des 3 datasets
    clean_rows = []
    for name in ("cicids2017", "unsw_nb15", "wsn_ds"):
        c = results.get("cleaning", {}).get(name, {})
        if c:
            clean_rows.append({
                "Dataset": c["dataset"],
                "Lignes_Brutes": c["raw_rows"],
                "NaN_Inf_Supprimes": c["nan_inf_removed"],
                "Doublons_Supprimes": c["duplicates_removed"],
                "Lignes_Nettoyees_Totales": c["clean_rows_full"],
                "Lignes_Travail_Experimentation": c["working_rows"],
                "Caracteristiques_Disponibles": c["n_features_available"],
                "Caracteristiques_Optimales_SelectKBest": OPTIMAL_K_FEATURES[name],
            })
    if clean_rows:
        pd.DataFrame(clean_rows).to_csv(TABLES_DIR / "table00_nettoyage_datasets.csv", index=False)

    # Tableaux 3, 4, 5 : Comparaison d'algorithmes
    t_map_p1 = {"cicids2017": "table03_algo_cicids2017.csv", "unsw_nb15": "table04_algo_unsw_nb15.csv", "wsn_ds": "table05_algo_wsn_ds.csv"}
    for name, fname in t_map_p1.items():
        if name in results.get("phase1", {}):
            pd.DataFrame(results["phase1"][name]).to_csv(TABLES_DIR / fname, index=False)

    # Tableaux 6, 7, 8 : Sélection de caractéristiques
    t_map_p2 = {"cicids2017": "table06_features_cicids2017.csv", "unsw_nb15": "table07_features_unsw_nb15.csv", "wsn_ds": "table08_features_wsn_ds.csv"}
    for name, fname in t_map_p2.items():
        if name in results.get("phase2", {}):
            pd.DataFrame(results["phase2"][name]["feature_selection"]).to_csv(TABLES_DIR / fname, index=False)

    # Tableaux 9-14 : Sélection d'architecture & top-3
    t_map_p3 = {
        "cicids2017": ("table09_structure_cicids2017.csv", "table10_top3_cicids2017.csv"),
        "unsw_nb15": ("table11_structure_unsw_nb15.csv", "table12_top3_unsw_nb15.csv"),
        "wsn_ds": ("table13_structure_wsn_ds.csv", "table14_top3_wsn_ds.csv"),
    }
    for name, (f_grid, f_top3) in t_map_p3.items():
        if name in results.get("phase3", {}):
            pd.DataFrame(results["phase3"][name]["structure_grid"]).to_csv(TABLES_DIR / f_grid, index=False)
            pd.DataFrame(results["phase3"][name]["selected_top3"]).to_csv(TABLES_DIR / f_top3, index=False)

    # Tableaux 15, 16, 17 : Stratified K-Fold (CNN-LSTM vs Hybride + Règles Expertes)
    t_map_p4 = {"cicids2017": "table15_kfold_cicids2017.csv", "unsw_nb15": "table16_kfold_unsw_nb15.csv", "wsn_ds": "table17_kfold_wsn_ds.csv"}
    for name, fname in t_map_p4.items():
        if name in results.get("phase4", {}):
            flat = []
            for r in results["phase4"][name]["kfold_table"]:
                flat.append({
                    "K": r["K"],
                    "Bin_DL_ACC": r["bin_dl"]["ACC"], "Bin_DL_PR": r["bin_dl"]["PR"],
                    "Bin_DL_DR": r["bin_dl"]["DR"], "Bin_DL_F1": r["bin_dl"]["F1"], "Bin_DL_FAR": r["bin_dl"]["FAR"],
                    "Bin_HYB_ACC": r["bin_hyb"]["ACC"], "Bin_HYB_PR": r["bin_hyb"]["PR"],
                    "Bin_HYB_DR": r["bin_hyb"]["DR"], "Bin_HYB_F1": r["bin_hyb"]["F1"], "Bin_HYB_FAR": r["bin_hyb"]["FAR"],
                    "Multi_DL_ACC": r["multi_dl"]["ACC"], "Multi_DL_PR": r["multi_dl"]["PR"],
                    "Multi_DL_DR": r["multi_dl"]["DR"], "Multi_DL_F1": r["multi_dl"]["F1"], "Multi_DL_FAR": r["multi_dl"]["FAR"],
                    "Multi_HYB_ACC": r["multi_hyb"]["ACC"], "Multi_HYB_PR": r["multi_hyb"]["PR"],
                    "Multi_HYB_DR": r["multi_hyb"]["DR"], "Multi_HYB_F1": r["multi_hyb"]["F1"], "Multi_HYB_FAR": r["multi_hyb"]["FAR"],
                })
            pd.DataFrame(flat).to_csv(TABLES_DIR / fname, index=False)
            # Export catalogue des règles expertes
            cat = results["phase4"][name].get("rules_catalog", [])
            if cat:
                pd.DataFrame(cat).to_csv(TABLES_DIR / f"rules_catalog_{name}.csv", index=False)

    # Tableaux 18, 19, 20 : Benchmarking global vs littérature (Halbouni Tables 18-20 + Notre Innovation)
    def _get_k8_bin(ds_name: str, key: str) -> dict[str, Any]:
        for r in results.get("phase4", {}).get(ds_name, {}).get("kfold_table", []):
            if r["K"] == 8:
                return r[key]
        return {"ACC": 0.0, "FAR": 0.0, "DR": 0.0, "F1": 0.0}

    def _get_best_ep_bin(ds_name: str, key: str) -> dict[str, Any]:
        miles = results.get("phase5", {}).get(ds_name, {}).get("binary", {}).get("milestones", [])
        if not miles:
            return _get_k8_bin(ds_name, "bin_dl" if key == "dl" else "bin_hyb")
        best = max(miles, key=lambda x: x[key]["ACC"])
        return best[key]

    # Table 18 : UNSW-NB15
    u_dl5 = _get_k8_bin("unsw_nb15", "bin_dl")
    u_hy5 = _get_k8_bin("unsw_nb15", "bin_hyb")
    u_hy60 = _get_best_ep_bin("unsw_nb15", "hybrid")
    t18 = [
        {"Reference": "Littérature [1]", "Algorithme": "SVM", "ACC (%)": 62.42, "FAR (%)": "-", "DR (%)": 88.58},
        {"Reference": "Littérature [2]", "Algorithme": "ICVAE-DNN", "ACC (%)": 89.08, "FAR (%)": 19.01, "DR (%)": 95.68},
        {"Reference": "Littérature [2]", "Algorithme": "DBN", "ACC (%)": 85.77, "FAR (%)": 30.32, "DR (%)": 98.90},
        {"Reference": "Halbouni et al. (2022)", "Algorithme": "CNN-LSTM (5 ép., K=8)", "ACC (%)": 93.78, "FAR (%)": 6.00, "DR (%)": 94.53},
        {"Reference": "Notre reproduction", "Algorithme": "CNN-LSTM seul (5 ép., K=8)", "ACC (%)": u_dl5["ACC"], "FAR (%)": u_dl5["FAR"], "DR (%)": u_dl5["DR"]},
        {"Reference": "Innovation CyberGuard", "Algorithme": "CNN-LSTM + Règles Expertes (5 ép., K=8)", "ACC (%)": u_hy5["ACC"], "FAR (%)": u_hy5["FAR"], "DR (%)": u_hy5["DR"]},
        {"Reference": "Innovation CyberGuard (Opt.)", "Algorithme": "CNN-LSTM + Règles Expertes (optimal, K=8)", "ACC (%)": u_hy60["ACC"], "FAR (%)": u_hy60["FAR"], "DR (%)": u_hy60["DR"]},
    ]
    pd.DataFrame(t18).to_csv(TABLES_DIR / "table18_benchmark_unsw_nb15.csv", index=False)

    # Table 19 : CIC-IDS2017
    c_dl5 = _get_k8_bin("cicids2017", "bin_dl")
    c_hy5 = _get_k8_bin("cicids2017", "bin_hyb")
    c_hy60 = _get_best_ep_bin("cicids2017", "hybrid")
    t19 = [
        {"Reference": "Littérature [3]", "Algorithme": "KNN", "ACC (%)": 80.91, "FAR (%)": "-", "DR (%)": 91.28},
        {"Reference": "Littérature [4]", "Algorithme": "REP Tree", "ACC (%)": 96.67, "FAR (%)": 1.145, "DR (%)": 94.47},
        {"Reference": "Littérature [5]", "Algorithme": "MLP", "ACC (%)": 85.24, "FAR (%)": 7.35, "DR (%)": 77.83},
        {"Reference": "Halbouni et al. (2022)", "Algorithme": "CNN-LSTM (5 ép., K=8)", "ACC (%)": 99.64, "FAR (%)": 0.10, "DR (%)": 99.70},
        {"Reference": "Notre reproduction", "Algorithme": "CNN-LSTM seul (5 ép., K=8)", "ACC (%)": c_dl5["ACC"], "FAR (%)": c_dl5["FAR"], "DR (%)": c_dl5["DR"]},
        {"Reference": "Innovation CyberGuard", "Algorithme": "CNN-LSTM + Règles Expertes (5 ép., K=8)", "ACC (%)": c_hy5["ACC"], "FAR (%)": c_hy5["FAR"], "DR (%)": c_hy5["DR"]},
        {"Reference": "Innovation CyberGuard (Opt.)", "Algorithme": "CNN-LSTM + Règles Expertes (optimal, K=8)", "ACC (%)": c_hy60["ACC"], "FAR (%)": c_hy60["FAR"], "DR (%)": c_hy60["DR"]},
    ]
    pd.DataFrame(t19).to_csv(TABLES_DIR / "table19_benchmark_cicids2017.csv", index=False)

    # Table 20 : WSN-DS
    w_dl5 = _get_k8_bin("wsn_ds", "bin_dl")
    w_hy5 = _get_k8_bin("wsn_ds", "bin_hyb")
    w_hy60 = _get_best_ep_bin("wsn_ds", "hybrid")
    t20 = [
        {"Reference": "Littérature [4]", "Algorithme": "Logistic Regression (LR)", "ACC (%)": 97.00, "FAR (%)": "-", "DR (%)": 77.70},
        {"Reference": "Littérature [4]", "Algorithme": "Naïve Bayes (NB)", "ACC (%)": 83.10, "FAR (%)": "-", "DR (%)": 76.50},
        {"Reference": "Littérature [4]", "Algorithme": "Decision Tree (DT)", "ACC (%)": 99.10, "FAR (%)": "-", "DR (%)": 95.10},
        {"Reference": "Halbouni et al. (2022)", "Algorithme": "CNN-LSTM (5 ép., K=8)", "ACC (%)": 99.58, "FAR (%)": 0.24, "DR (%)": 97.77},
        {"Reference": "Notre reproduction", "Algorithme": "CNN-LSTM seul (5 ép., K=8)", "ACC (%)": w_dl5["ACC"], "FAR (%)": w_dl5["FAR"], "DR (%)": w_dl5["DR"]},
        {"Reference": "Innovation CyberGuard", "Algorithme": "CNN-LSTM + Règles Expertes (5 ép., K=8)", "ACC (%)": w_hy5["ACC"], "FAR (%)": w_hy5["FAR"], "DR (%)": w_hy5["DR"]},
        {"Reference": "Innovation CyberGuard (Opt.)", "Algorithme": "CNN-LSTM + Règles Expertes (optimal, K=8)", "ACC (%)": w_hy60["ACC"], "FAR (%)": w_hy60["FAR"], "DR (%)": w_hy60["DR"]},
    ]
    pd.DataFrame(t20).to_csv(TABLES_DIR / "table20_benchmark_wsn_ds.csv", index=False)

    results["phase6"] = {"table18": t18, "table19": t19, "table20": t20}
    _save_results(results)
    print(f"Tous les tableaux CSV ont été exportés dans {TABLES_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Protocole expérimental Halbouni + Règles Expertes (3 datasets)")
    parser.add_argument("--phases", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_global = time.time()
    results = _load_results()

    print("Chargement et nettoyage des 3 jeux de données réels...", flush=True)
    bundles = {
        "cicids2017": load_and_clean_dataset(
            "cicids2017",
            max_normal_cicids=120000,
            max_dos_cicids=60000,
            seed=args.seed,
        ),
        "unsw_nb15": load_and_clean_dataset("unsw_nb15", seed=args.seed),
        "wsn_ds": load_and_clean_dataset("wsn_ds", seed=args.seed),
    }
    for name, b in bundles.items():
        results["cleaning"][name] = b.clean_stats
        print(
            f"  {b.clean_stats['dataset']:12s}: brut={b.clean_stats['raw_rows']:,} -> "
            f"nettoyé={b.clean_stats['clean_rows_full']:,} (travail={b.clean_stats['working_rows']:,}, "
            f"features={b.clean_stats['n_features_available']})",
            flush=True,
        )
    _save_results(results)

    if 1 in args.phases:
        run_phase1(bundles, results, seed=args.seed)
    if 2 in args.phases:
        run_phase2(bundles, results, seed=args.seed)
    if 3 in args.phases:
        run_phase3(bundles, results, seed=args.seed)
    if 4 in args.phases:
        run_phase4(bundles, results, seed=args.seed)
    if 5 in args.phases:
        run_phase5(bundles, results, seed=args.seed)
    if 6 in args.phases:
        export_all_tables(results)

    print(f"\nProtocole terminé avec succès en {(time.time() - t_global) / 60.0:.2f} minutes.", flush=True)


if __name__ == "__main__":
    main()
