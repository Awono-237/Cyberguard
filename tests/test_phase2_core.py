"""Tests unitaires et d'intégration du cœur Phase 2 (Datasets, AI, Règles, Évaluation)."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from cyberguard.datasets import (
    DeterministicCategoricalEncoder,
    assign_session_blocks,
    clean_flows,
    generate_synthetic_dataset,
    make_windows,
    rebalance_windows,
    split_by_blocks,
)
from cyberguard.evaluation import decompose_far_reduction
from cyberguard.pipeline import analyze_dataframe, load_pipeline, train_and_evaluate
from cyberguard.rules import AdaptiveFusion, ExpertRuleEngine


def test_deterministic_categorical_encoder_and_unseen_values() -> None:
    df_tr = pd.DataFrame({
        "proto": ["tcp", "udp", "icmp"] * 10,
        "service": [f"svc_{i}" for i in range(20)] + ["http"] * 10,
        "dur": np.linspace(0.1, 3.0, 30),
    })
    enc = DeterministicCategoricalEncoder().fit(df_tr)
    out1 = enc.transform(df_tr)
    out2 = DeterministicCategoricalEncoder.from_dict(enc.to_dict()).transform(df_tr)
    assert list(out1.columns) == list(out2.columns)
    assert np.allclose(out1.to_numpy(), out2.to_numpy())

    # Catégorie inconnue à l'inférence : mêmes colonnes conservées sans erreur
    df_new = pd.DataFrame({"proto": ["sctp"], "service": ["nouveau_svc"], "dur": [1.2]})
    out_new = enc.transform(df_new)
    assert list(out_new.columns) == list(out1.columns)
    assert out_new.shape == (1, out1.shape[1])


def test_zero_leakage_block_split_and_pure_alignment() -> None:
    df = generate_synthetic_dataset("cicids", n_total=2400, seed=42)
    df, _ = clean_flows(df)
    y = pd.Categorical(df["label"]).codes
    groups = df["src_id"].to_numpy()

    blocks = assign_session_blocks(y, groups=groups, block_size=50)
    i_tr, i_va, i_te = split_by_blocks(y, blocks, seed=42)

    assert set(blocks[i_tr]).isdisjoint(set(blocks[i_va]))
    assert set(blocks[i_tr]).isdisjoint(set(blocks[i_te]))
    assert set(blocks[i_va]).isdisjoint(set(blocks[i_te]))

    X_dummy = np.arange(len(df) * 2, dtype=float).reshape(len(df), 2)
    W_X, W_y, win_idx = make_windows(X_dummy, y[i_tr], window=10, groups=blocks[i_tr], return_indices=True)
    # Vérifie qu'aucune fenêtre ne traverse deux blocs
    win_blocks = blocks[i_tr][win_idx]
    assert np.all(win_blocks == win_blocks[:, [0]])
    assert len(W_X) == len(W_y) == len(win_idx)


def test_rebalance_windows_preserves_shape() -> None:
    rng = np.random.RandomState(42)
    W_X = rng.randn(120, 10, 4)
    W_y = np.array([0] * 100 + [1] * 15 + [2] * 5)
    W_bal, y_bal, stats = rebalance_windows(W_X, W_y, dataset="cicids", seed=42, fast_mode=True)
    assert W_bal.ndim == 3
    assert W_bal.shape[1:] == (10, 4)
    assert len(W_bal) == len(y_bal)
    assert stats["apres"][2] >= stats["avant"][2]


def test_r3_virtual_rule_does_not_favor_benign() -> None:
    classes = ["BENIGN", "DoS Hulk", "PortScan", "DDoS", "DoS GoldenEye", "FTP-Patator", "SSH-Patator", "Bot"]
    key_names = ["Flow Duration", "Flow Bytes/s", "FIN Flag Count"]
    eng = ExpertRuleEngine(classes, key_names, benign_idx=0)

    rng = np.random.RandomState(0)
    W_ben = np.column_stack([
        rng.uniform(10, 100, 100),
        rng.uniform(500, 5000, 100),
        np.zeros(100),
    ])[:, None, :].repeat(10, axis=1)
    y_ben = np.zeros(100, dtype=int)
    eng.calibrate(W_ben, y_ben)

    # Flux très long et très bas débit -> doit déclencher R3 (virtuelle)
    W_slow = np.array([[[500.0, 1.0, 0.0]] * 10], dtype=float)
    Pr, cov, wgt, rid, _, virt = eng.infer(W_slow)
    assert rid[0] == "R3"
    assert bool(virt[0]) is True
    assert cov[0] == 1.0
    assert Pr[0].argmax() != 0  # Ne doit jamais favoriser BENIGN


def test_decompose_far_no_double_counting() -> None:
    rng = np.random.RandomState(7)
    n, C = 40, 3
    y_true = np.array([0] * 25 + [1] * 10 + [2] * 5)
    P_dl = np.full((n, C), 0.1)
    P_dl[np.arange(n), y_true] = 0.8
    P_dl[0] = [0.2, 0.45, 0.35]  # Faux positif DL corrigé par R0
    P_dl[1] = [0.35, 0.40, 0.25]  # Faux positif DL supprimé (conf < 0.60, cov=0)

    P_rules = np.full((n, C), 1.0 / C)
    cov = np.zeros(n)
    w_rules = np.zeros(n)
    rid = np.full(n, "ABSTENTION", dtype=object)
    P_rules[0] = [0.95, 0.025, 0.025]
    cov[0] = 1.0
    w_rules[0] = 0.95
    rid[0] = "R0"

    fusion = AdaptiveFusion(benign_idx=0, n_classes=C)
    dec = decompose_far_reduction(y_true, P_dl, P_rules, cov, w_rules, rid, fusion, benign_idx=0)
    total = sum(dec.values())
    assert 99.5 <= total <= 100.5


def test_end_to_end_train_save_reload_and_analyze() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        res = train_and_evaluate(
            dataset="cicids",
            demo=True,
            n_demo=2500,
            epochs=4,
            seed=42,
            models_dir=tmpdir,
            fast_mode=True,
        )
        save_dir = res["summary"]["artifacts_dir"]
        assert os.path.exists(os.path.join(save_dir, "dataset_artifacts.json"))
        assert os.path.exists(os.path.join(save_dir, "scaler.json"))
        assert os.path.exists(os.path.join(save_dir, "rules_calibrated.json"))
        assert os.path.exists(os.path.join(save_dir, "fusion_params.json"))
        assert os.path.exists(os.path.join(save_dir, "cnn_lstm_meta.json"))
        assert os.path.exists(os.path.join(save_dir, "evaluation_report.json"))

        bundle = load_pipeline(save_dir)
        df_new = generate_synthetic_dataset("cicids", n_total=300, seed=99)
        analysis = analyze_dataframe(df_new, bundle)
        assert analysis["n_windows"] > 0
        assert len(analysis["predictions_df"]) == analysis["n_windows"]
        assert set(analysis["predictions_df"]["statut"]).issubset({"benin", "alerte", "suspect_non_confirme"})
