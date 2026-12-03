"""End-to-end verification tests for API consistency, validation, and offline parity."""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.predictor import RustPredictorService


def test_api_matches_offline_20_random_rows() -> None:
    """Test /predict on 20 random rows from data.parquet against offline predictor_df."""
    df = pd.read_parquet("data/processed/data.parquet")
    sample = df.sample(n=20, random_state=12345).reset_index(drop=True)

    service = RustPredictorService()
    offline = service.predict_df(sample[["ex_re", "ex_im", "ey_re", "ey_im", "angle_deg"]])

    with TestClient(app) as client:
        # 1. Health & Stats
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        st = client.get("/stats")
        assert st.status_code == 200
        assert "dataset" in st.json() and "model" in st.json()

        # 2. 20 random rows exact parity
        for i, row in sample.iterrows():
            payload = {
                "ex_re": float(row["ex_re"]),
                "ex_im": float(row["ex_im"]),
                "ey_re": float(row["ey_re"]),
                "ey_im": float(row["ey_im"]),
                "angle_deg": float(row["angle_deg"]),
            }
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 200, resp.text
            body = resp.json()

            assert abs(body["predicted_rust_pct"] - round(float(offline["pred"][i]), 2)) <= 1e-2
            assert abs(body["interval_low"] - round(float(offline["interval_low"][i]), 2)) <= 1e-2
            assert abs(body["interval_high"] - round(float(offline["interval_high"][i]), 2)) <= 1e-2
            assert 0.0 <= body["predicted_rust_pct"] <= 100.0
            assert body["interval_low"] <= body["predicted_rust_pct"] <= body["interval_high"]

        # 3. Validation & out-of-range warning
        bad_angle = client.post(
            "/predict",
            json={"ex_re": 0.1, "ex_im": 0.1, "ey_re": 0.1, "ey_im": 0.1, "angle_deg": 400.0},
        )
        assert bad_angle.status_code == 422

        oor = client.post(
            "/predict",
            json={"ex_re": 5.0, "ex_im": 0.1, "ey_re": 0.1, "ey_im": 0.1, "angle_deg": 45.0},
        )
        assert oor.status_code == 200
        assert len(oor.json()["out_of_range_warnings"]) >= 1

        # 4. Batch CSV upload
        csv_buf = io.StringIO()
        sample[["ex_re", "ex_im", "ey_re", "ey_im", "angle_deg"]].to_csv(csv_buf, index=False)
        batch = client.post(
            "/predict-batch?format=json",
            files={"file": ("test.csv", csv_buf.getvalue().encode("utf-8"), "text/csv")},
        )
        assert batch.status_code == 200
        assert batch.json()["n_rows"] == 20
