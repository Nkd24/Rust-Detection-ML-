"""FastAPI backend serving Rust % predictions, batch CSV scoring, and precomputed stats."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.predictor import RustPredictorService


DATA_PATH = Path("data/processed/data.parquet")
STATIC_DIR = Path("app/static")

_predictor: Optional[RustPredictorService] = None
_demo_df: Optional[pd.DataFrame] = None


class PredictRequest(BaseModel):
    ex_re: float = Field(..., description="Real part of Ex field")
    ex_im: float = Field(..., description="Imaginary part of Ex field")
    ey_re: float = Field(..., description="Real part of Ey field")
    ey_im: float = Field(..., description="Imaginary part of Ey field")
    angle_deg: float = Field(..., ge=0.0, le=360.0, description="Measurement angle in degrees [0, 360]")

    @field_validator("ex_re", "ex_im", "ey_re", "ey_im", "angle_deg")
    @classmethod
    def check_finite(cls, v: float) -> float:
        if not np.isfinite(v):
            raise ValueError("Input must be a finite number.")
        return float(v)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor, _demo_df
    _predictor = RustPredictorService()
    if DATA_PATH.exists():
        # Cache a deterministic 20,000-row slice (including test files 9 & 10) for instant /random-example
        df_full = pd.read_parquet(DATA_PATH)
        _demo_df = df_full.sample(n=min(20_000, len(df_full)), random_state=42).reset_index(drop=True)
    yield


app = FastAPI(
    title="Rust % Electromagnetic Field Predictor",
    description="Ensemble ML prediction API for estimating corrosion Rust % from complex Ex/Ey field measurements.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_predictor() -> RustPredictorService:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    return _predictor


@app.get("/health")
def health() -> Dict[str, Any]:
    pred = _get_predictor()
    return {
        "status": "ok",
        "model_loaded": True,
        "n_features": len(pred.feature_cols),
        "cv_mae": pred.metrics.get("cv_ensemble", {}).get("mae"),
        "test_mae": pred.metrics.get("final_test", {}).get("mae"),
    }


@app.get("/stats")
def stats() -> Dict[str, Any]:
    pred = _get_predictor()
    if not pred.stats:
        raise HTTPException(status_code=404, detail="Precomputed stats.json not found.")
    return pred.stats


@app.get("/random-example")
def random_example(group: Optional[str] = None) -> Dict[str, Any]:
    if _demo_df is None or _demo_df.empty:
        raise HTTPException(status_code=404, detail="Dataset parquet not available for random sampling.")
    pool = _demo_df
    if group in ("A", "B"):
        pool = pool[pool["group"] == group]
    row = pool.sample(n=1).iloc[0]
    return {
        "ex_re": round(float(row["ex_re"]), 6),
        "ex_im": round(float(row["ex_im"]), 6),
        "ey_re": round(float(row["ey_re"]), 6),
        "ey_im": round(float(row["ey_im"]), 6),
        "angle_deg": round(float(row["angle_deg"]), 2),
        "actual_rust_pct": round(float(row["rust_pct"]), 1),
        "group": str(row["group"]),
        "file_id": int(row["file_id"]),
    }


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    pred = _get_predictor()
    return pred.predict_single(
        ex_re=req.ex_re,
        ex_im=req.ex_im,
        ey_re=req.ey_re,
        ey_im=req.ey_im,
        angle_deg=req.angle_deg,
    )


@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...), format: str = "json") -> Any:
    pred = _get_predictor()
    raw_bytes = await file.read()
    try:
        df_in = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    # Normalize flexible column names
    rename_map = {
        "Ex_re": "ex_re",
        "Ex_im": "ex_im",
        "Ey_re": "ey_re",
        "Ey_im": "ey_im",
        "Angle": "angle_deg",
        "angle": "angle_deg",
    }
    df_in = df_in.rename(columns={k: v for k, v in rename_map.items() if k in df_in.columns})
    required = ["ex_re", "ex_im", "ey_re", "ey_im", "angle_deg"]
    missing = [c for c in required if c not in df_in.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"CSV missing required columns: {missing}")

    if len(df_in) == 0 or len(df_in) > 50_000:
        raise HTTPException(status_code=400, detail="CSV must contain between 1 and 50,000 rows.")

    for c in required:
        df_in[c] = pd.to_numeric(df_in[c], errors="coerce")
    if df_in[required].isna().any().any():
        raise HTTPException(status_code=400, detail="CSV contains non-numeric or missing values in required columns.")
    if ((df_in["angle_deg"] < 0) | (df_in["angle_deg"] > 360)).any():
        raise HTTPException(status_code=400, detail="All angle_deg values must be within [0, 360].")

    out = pred.predict_df(df_in[required])
    df_out = df_in.copy()
    df_out["predicted_rust_pct"] = np.round(out["pred"], 2)
    df_out["interval_low_90"] = np.round(out["interval_low"], 2)
    df_out["interval_high_90"] = np.round(out["interval_high"], 2)
    df_out["group_pred"] = np.where(out["prob_group_b"] >= 0.5, "B", "A")
    df_out["prob_group_b"] = np.round(out["prob_group_b"], 4)

    if format == "csv":
        buf = io.StringIO()
        df_out.to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=rust_predictions.csv"},
        )

    return {
        "n_rows": len(df_out),
        "rows": df_out.head(500).to_dict(orient="records"),
    }


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)
