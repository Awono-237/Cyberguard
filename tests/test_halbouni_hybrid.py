"""Tests unitaires pour le module Halbouni CNN-LSTM + Règles Expertes (3 datasets)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cyberguard.halbouni_hybrid.datasets import DatasetBundle, prepare_fold_data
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
)


def test_models_architectures_output_shapes() -> None:
    for builder in (build_cnn_lstm_halbouni, build_cnn_only, build_lstm_only, build_lstm_cnn):
        m = compile_model(builder(n_features=18, n_classes=5, n_layers=3, dropout_rate=0.2))
        out = m.predict(np.zeros((4, 18, 1), dtype=np.float32), verbose=0)
        assert out.shape == (4, 5)
        assert np.allclose(out.sum(axis=1), 1.0, atol=1e-4)


def test_wsn_leach_expert_rules_and_fusion() -> None:
    rng = np.random.RandomState(42)
    n = 300
    cols = ["Is_CH", "ADV_S", "SCH_S", "DATA_R", "Data_Sent_To_BS", "JOIN_R", "Expaned Energy"]
    X = np.zeros((n, len(cols)), dtype=np.float32)
    y = np.zeros(n, dtype=np.int32)

    # Normal (0..199): Is_CH=0, ADV_S=0, SCH_S=0
    X[:200, 6] = rng.uniform(0.1, 0.5, 200)
    # Flooding (200..249): Is_CH=1, ADV_S>=5
    X[200:250, 0] = 1
    X[200:250, 1] = rng.randint(5, 20, 50)
    y[200:250] = 1
    # Blackhole (250..299): Is_CH=1, ADV_S=1, DATA_R>10, Data_Sent_To_BS=0
    X[250:300, 0] = 1
    X[250:300, 1] = 1
    X[250:300, 3] = rng.randint(10, 50, 50)
    X[250:300, 4] = 0
    y[250:300] = 2

    classes = ["Normal", "Flooding", "Blackhole"]
    eng = DomainExpertRuleEngine("wsn_ds", classes, cols, normal_idx=0, seed=42).fit(X, y)
    P_rules, cov, conf, rid = eng.infer(X)
    assert P_rules.shape == (n, 3)
    assert (P_rules.argmax(1) == y).mean() >= 0.95
    assert len(eng.get_rules_summary()) >= 3

    # Vérifie fusion adaptative
    P_dl = np.full((n, 3), 1.0 / 3.0)
    fus = AdaptiveNeuroSymbolicFusion(n_classes=3, normal_idx=0).fit(P_dl, P_rules, cov, y)
    pred, S, alpha = fus.predict(P_dl, P_rules, cov)
    assert (pred == y).mean() >= 0.95
    assert S.shape == (n, 3)
    assert np.all((alpha > 0.0) & (alpha < 1.0))


def test_metrics_formulas_exact() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    m = compute_binary_metrics(y_true, y_pred)
    # TP=3, TN=3, FP=1, FN=1 => ACC=75%, DR=75%, PR=75%, FAR=25%, F1=75%
    assert m["ACC"] == 75.0
    assert m["DR"] == 75.0
    assert m["PR"] == 75.0
    assert m["FAR"] == 25.0
    assert m["F1"] == 75.0

    mc = compute_multiclass_metrics(y_true, y_pred, n_classes=2)
    assert mc["ACC"] == 75.0
    pc = compute_per_class_dr_far(y_true, y_pred, ["Normal", "Attack"])
    assert pc["Attack"]["DR"] == 75.0
    assert pc["Attack"]["FAR"] == 25.0


def test_prepare_fold_data_no_leakage() -> None:
    rng = np.random.RandomState(0)
    df = pd.DataFrame(rng.randn(200, 10), columns=[f"f{i}" for i in range(10)])
    y_multi = np.array([0] * 120 + [1] * 40 + [2] * 40, dtype=np.int32)
    y_bin = (y_multi != 0).astype(np.int32)
    bundle = DatasetBundle(
        name="wsn_ds",
        X_df=df,
        y_binary=y_bin,
        y_multi=y_multi,
        multi_classes=["Normal", "Flooding", "Blackhole"],
        binary_classes=["Normal", "Attack"],
        cat_cols=[],
        clean_stats={},
    )
    fold = prepare_fold_data(bundle, task="multiclass", n_features=6, k_folds=4, fold_index=0, seed=42)
    assert fold["X_tr_seq"].shape[1:] == (6, 1)
    assert fold["X_te_seq"].shape == (40, 6, 1)
    # StandardScaler centré sur Train : moyenne proche de 0 sur Train
    assert abs(float(fold["X_tr_seq"].mean())) < 1e-4
