"""Tests Phase 6 : Audit lecture seule des CSV et protocole d'évaluation reproductible."""

from __future__ import annotations

import json
import os
import tempfile

import pandas as pd

from scripts.run_phase6_evaluation import audit_dataset_directory, evaluate_dataset_protocol


def test_phase6_audit_reports_missing_directories_gracefully() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        res = audit_dataset_directory("cicids", tmp)
        assert res["available"] is False
        assert res["file_count"] == 0


def test_phase6_audit_read_only_and_detects_anomalies() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "sample.csv")
        raw_content = (
            "Flow ID,Flow Duration,Flow Duration.1,Label\n"
            "f1,100,100,BENIGN\n"
            "f1,100,100,BENIGN\n"
            "f2,,200,DoS Hulk\n"
            "f3,inf,300,FTP-Patator\n"
        )
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            f.write(raw_content)

        mtime_before = os.path.getmtime(csv_path)
        audit = audit_dataset_directory("cicids", tmp)
        mtime_after = os.path.getmtime(csv_path)

        assert mtime_before == mtime_after
        with open(csv_path, "r", encoding="utf-8") as f:
            assert f.read() == raw_content

        assert audit["available"] is True
        assert audit["total_rows_raw"] == 4
        file_rep = audit["files"][0]
        assert "Flow Duration.1" in file_rep["duplicate_dot1_cols"]
        assert "Flow ID" in file_rep["leakage_cols_detected"]
        assert file_rep["rows_with_nan"] == 1
        assert file_rep["inf_cells"] == 1
        assert file_rep["exact_duplicate_rows"] == 1


def test_phase6_protocol_exports_all_matrices_and_timings() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        summary = evaluate_dataset_protocol(
            dataset="cicids",
            data_path=None,
            output_dir=tmp,
            models_dir="",
            epochs=2,
            seed=42,
            demo_synthetic=True,
            n_demo=2500,
            fast_mode=True,
        )
        assert summary["executed"] is True
        assert summary["synthetic_mode"] is True

        out_dir = os.path.join(tmp, "cicids")
        cmp_df = pd.read_csv(os.path.join(out_dir, "comparison_summary.csv"), index_col=0)
        for approach in ("CNN-LSTM seul", "Règles expertes seules", "Hybride (CNN-LSTM + Règles)"):
            assert approach in cmp_df.index
        for col in ("Accuracy", "Precision", "Recall", "F1", "FAR", "FNR", "train_time_s", "infer_ms_per_window"):
            assert col in cmp_df.columns

        for name in ("cnn_lstm", "rules", "hybrid"):
            cm = pd.read_csv(os.path.join(out_dir, f"confusion_matrix_{name}.csv"), index_col=0)
            assert cm.shape == (8, 8)
            pc = pd.read_csv(os.path.join(out_dir, f"per_class_{name}.csv"), index_col=0)
            assert len(pc) == 8

        with open(os.path.join(out_dir, "phase6_report.json"), "r", encoding="utf-8") as f:
            rep = json.load(f)
        assert set(["cnn_lstm_train_s", "rules_calibrate_s", "fusion_fit_s", "hybrid_infer_s"]).issubset(
            rep["timings_s"].keys()
        )
