# Rust % Electromagnetic Field Predictor & Analytics Dashboard

End-to-end machine learning pipeline and FastAPI + Plotly web application that predicts corrosion **Rust % (0–100%)** with **90% conformalized prediction intervals** from complex electromagnetic field measurements (`Ex_re, Ex_im, Ey_re, Ey_im, angle_deg`).

---

## Project Structure

```
Rust_ML/
  data/
    raw/                # 20 Excel files: Ex_Field_1..10.xlsx, Ey_Field_1..10.xlsx
    processed/
      data.parquet      # Tidy 1,001,000-row table (10 files x 100 angles x 1001 rust levels)
      data_summary.json # Automated data integrity & group clustering checks
  src/
    data_prep.py        # Excel -> Parquet converter with strict layout & NaN assertions
    features.py         # Shared physics-informed feature pipeline + periodic reference splines
    validation.py       # Leak-free file-grouped CV, LOFO, 30-deg angle holdout, metrics
    nn_infer.py         # Pure-NumPy inference for exported PyTorch ResNet weights
    nn_model.py         # PyTorch Residual MLP (RustResNet) with MPS/CUDA GPU training
    train_nn_worker.py  # Subprocess worker for PyTorch training (clean OpenMP isolation)
    train.py            # Full training, Optuna option, 4-model ensemble, CQR calibration
    evaluate.py         # Generates models/stats.json and diagnostic plots in models/plots/
  models/
    model_bundle.joblib # Saved transformer, 4-model experts, quantile models, curve LUT
    metrics.json        # Full Group-CV, LOFO, Angle Holdout, and untouched Test metrics
    stats.json          # Precomputed dataset & model statistics served at /stats
    experiments.csv     # Model comparison log
    plots/              # Diagnostic PNG plots (pred_vs_true, residuals, mae_by_rust_bin, FI)
  app/
    main.py             # FastAPI backend (/predict, /predict-batch, /stats, /health, /random-example)
    predictor.py        # Thread-safe cached inference service
    static/
      index.html        # Responsive Tailwind + Plotly single-page UI (Predict & Statistics tabs)
      app.js            # Interactive charts, batch CSV scoring, history table, dark/light mode
  notebooks/
    eda.ipynb           # Exploratory Data Analysis notebook
  tests/
    test_api_consistency.py # 20-row API vs offline parity, validation, and batch tests
  requirements.txt
  Dockerfile
```

---

## Key Data & Physics Findings

1. **Two Distinct Physical Regimes (Group A vs Group B)**:
   - **Group A (`files 1, 2, 3, 4, 6, 10`)**: Large angular variation (std `0.30–0.53`), strong rust response (`|Ey_im|` mean swing `0.281` from `0%` to `100%` rust), and inter-file realization noise of `~0.030–0.033` (SNR `3.76–8.57`).
   - **Group B (`files 5, 7, 8, 9`)**: Very low inter-file noise (`~0.0020–0.0023`), but a static angular background (`~0.18–0.23` std) that is **~50x larger** than the rust-induced signal swing (`0.0034–0.0055`, SNR `1.67–2.42`).
   - A lightweight LightGBM group classifier on base features separates Group A vs Group B on completely unseen files with `AUC > 0.9999` (`99.999%` accuracy).
2. **Boundary & Duplicate Behavior**:
   - Within each group, `rust = 0.0%` and `rust = 100.0%` values are identical across files (`max diff = 0.000000`), while Group A and Group B differ strongly at both endpoints.
   - `rust = 0.0%` and `rust = 0.1%` rows are identical (`max abs diff = 0.000000`) across all 10 experiments.
3. **Angular Periodicity & Sharp Lobes**:
   - Sharp electromagnetic scattering lobes appear around `45°, 135°, 225°, 315°`, so harmonic encodings (`sin/cos(k*theta), k=1..4`), rotated-frame projections (`E_par, E_perp`), Stokes polarization parameters, and **periodic cubic-spline baseline subtraction** fitted strictly per training fold are critical.

---

## Validation & Model Results

**Zero row-level leakage:** All development evaluations group strictly by `file_id` across 8 development files (`1..8`), keeping **File 9 (Group B)** and **File 10 (Group A)** completely untouched until final evaluation.

| Model | Group-CV MAE | Group-CV RMSE | R² | Group A MAE | Group B MAE |
|---|---:|---:|---:|---:|---:|
| Reported Baseline (LightGBM, 7/3 split) | 8.500 | 12.300 | — | 5.800 | 14.000 |
| LightGBM Single (Base Features, Group-CV) | 8.371 | 11.995 | 0.8277 | 5.381 | 13.354 |
| LightGBM Two-Expert (Optuna + Ref, Group-CV) | 7.808 | 11.886 | 0.8308 | 4.980 | 12.521 |
| XGBoost Two-Expert (Hist L1 + Ref, Group-CV) | 7.859 | 11.793 | 0.8334 | 5.032 | 12.571 |
| CatBoost Two-Expert (MAE + Ref, Group-CV) | 7.853 | 11.904 | 0.8303 | 5.053 | 12.520 |
| PyTorch ResNet Two-Expert (MPS, Group-CV) | 7.709 | 11.874 | 0.8312 | 4.915 | 12.367 |
| **Final 4-Model Ensemble (Group-CV OOF)** | **7.689** | **11.782** | **0.8338** | **4.898** | **12.342** |
| **Final 4-Model Ensemble (Untouched Test Files 9 & 10)** | **8.767\*** | **13.234\*** | **0.7902** | **4.849** | **12.685** |

*\*Note: Test Files 9 & 10 have a 50/50 split between Group A and Group B (1 file each), whereas the full dataset and Group-CV dev set are 60% Group A / 40% Group B (dataset-weighted Test MAE = `0.6 × 4.849 + 0.4 × 12.685 = 7.983`). On both groups individually, the final ensemble beats the baseline (`4.849` vs `5.800` on Group A, `12.685` vs `14.000` on Group B).*

- **Leave-One-File-Out (8-fold, LGBM Two-Expert)**: `MAE = 7.798`, `RMSE = 11.875`, `R² = 0.8311` (Group A files `4.93–5.01`, Group B files `12.38–12.80`).
- **30-Degree Angle-Sector Holdout (LGBM Two-Expert)**: `MAE = 15.047` (`Group A = 7.937`, `Group B = 26.895`).
- **90% Conformalized Quantile Regression (CQR) Empirical Coverage**: `90.0%` on Group-CV OOF (`90.0%` Group A, `90.0%` Group B) and **`90.2%`** on untouched Test Files 9 & 10.

---

## Quickstart

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Prepare tidy Parquet dataset from data/raw/*.xlsx
python src/data_prep.py

# 3. Train models, run Group CV / LOFO / Angle Holdout, evaluate Test Set, and build stats
python src/train.py
# Optional: re-run Optuna tuning
# python src/train.py --tune --trials 25

# 4. Run API consistency tests (20 random rows offline vs HTTP API parity)
pytest -v tests/test_api_consistency.py

# 5. Start FastAPI + Web App
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

### Docker

```bash
docker build -t rust-predictor .
docker run -p 8000:8000 rust-predictor
```

---

## Limitations & Next Steps

### Current Limitations
- **Group B Low SNR**: Because Group B's static background field is ~50x larger than its rust signal (`~0.004` swing vs `~0.002` inter-file noise), single-point measurements in Group B carry ~12.3–12.7% MAE even with baseline subtraction.
- **Wide Angular Gaps**: Sharp lobes at 45°/135°/225°/315° mean predictions inside unmeasured 30-degree sectors degrade (especially for Group B) compared to measurements near the 3.6° calibration grid.
- **0.0% vs 0.1% Duplicate**: Raw measurements at `0.0%` and `0.1%` rust are identical in all 10 files.

### Suggested Next Steps
1. **Multi-Angle Aggregation at Inference**: If a user can supply measurements at 2–4 angles (e.g., `0°, 45°, 90°`) for the same sample, averaging or joint inference reduces inter-file noise by $\sqrt{N}$ — especially impactful for Group B.
2. **Higher-Density Calibration Near Lobes**: Sampling angles every `1°` around `35°–55°` (and symmetric quadrants) would tighten spline interpolation for arbitrary continuous query angles.
3. **Physics-Guided Monotonic Smoothing**: Applying post-hoc isotonic or spline smoothing over rust trajectories when sweeping full angular/rust scans.
