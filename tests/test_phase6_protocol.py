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


def test_loaders_handle_unsw_lowercase_label_and_cicids_parquet() -> None:
    from cyberguard.datasets.loader import load_cicids, load_unsw

    with tempfile.TemporaryDirectory() as tmp:
        unsw_dir = os.path.join(tmp, "unsw")
        os.makedirs(unsw_dir)
        pd.DataFrame({
            "id": [1, 2],
            "dur": [0.1, 0.2],
            "proto": ["tcp", "udp"],
            "attack_cat": ["Normal", "Exploits"],
            "label": [0, 1],
        }).to_csv(os.path.join(unsw_dir, "unsw_train.csv"), index=False)

        df_u = load_unsw(unsw_dir)
        assert isinstance(df_u["label"], pd.Series)
        assert list(df_u["label"]) == ["Normal", "Exploits"]
        assert "id" not in df_u.columns and "attack_cat" not in df_u.columns

        cic_dir = os.path.join(tmp, "cic")
        os.makedirs(cic_dir)
        pd.DataFrame({
            "Flow Duration": [100, 200],
            "Packet Length Min": [40, 60],
            "Init Fwd Win Bytes": [8192, 4096],
            "Label": ["Benign", "DDoS"],
        }).to_parquet(os.path.join(cic_dir, "part.parquet"), index=False)

        df_c = load_cicids(cic_dir)
        assert list(df_c["label"]) == ["BENIGN", "DDoS"]
        assert "Min Packet Length" in df_c.columns
        assert "Init_Win_bytes_forward" in df_c.columns


def test_evaluation_dashboard_renders_all_matplotlib_charts(monkeypatch) -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setenv("CYBERGUARD_ALERTS_DB", os.path.join(tmp, "charts_ui.db"))
        app_path = str(Path(__file__).resolve().parents[1] / "app.py")

        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        at.sidebar.radio[0].set_value("Évaluation des performances").run()
        assert not at.exception
        rendered = " ".join(str(el.value) for el in at.success)
        assert "données réelles indépendantes" in rendered
        md_txt = " ".join(str(el.value) for el in at.markdown)
        assert "Diagnostic S.O.C" in md_txt
        assert "AdaptiveFusion" in md_txt

        # Bascule aussi sur unsw
        sel_box = next(s for s in at.selectbox if s.label == "Jeu de modèle évalué")
        sel_box.set_value("unsw").run()
        assert not at.exception

