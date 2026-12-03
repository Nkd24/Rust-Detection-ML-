"""End-to-end training pipeline: Group CV, Optuna option, 4 model families, ensemble, CQR, and final test.

Run:
    python src/train.py
    python src/train.py --tune --trials 30
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import os
import shutil
import subprocess
import time
import warnings
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from scipy.optimize import minimize
from xgboost import XGBRegressor

from src.evaluate import build_website_stats
from src.features import ReferenceFieldTransformer, compute_base_features
from src.nn_infer import predict_resnet_numpy
from src.validation import (
    ANGLE_SECTORS,
    DEV_FILE_IDS,
    compute_metrics,
    get_dev_and_test,
    iter_lofo_folds,
    iter_stratified_group_folds,
)


DATA_PATH = Path("data/processed/data.parquet")
MODELS_DIR = Path("models")
WORK_DIR = MODELS_DIR / "tmp_work"

# Optuna-tuned default hyperparameters (can be refreshed via --tune)
DEFAULT_LGBM_A = {
    "objective": "huber",
    "alpha": 4.1112437072344,
    "learning_rate": 0.06,
    "num_leaves": 129,
    "min_child_samples": 220,
    "subsample": 0.82,
    "subsample_freq": 1,
    "colsample_bytree": 0.60,
    "reg_alpha": 4.98,
    "reg_lambda": 2.72,
    "n_estimators": 900,
    "n_jobs": -1,
    "verbose": -1,
}

DEFAULT_LGBM_B = {
    "objective": "regression_l1",
    "learning_rate": 0.0356946437780344,
    "num_leaves": 165,
    "min_child_samples": 683,
    "subsample": 0.9042987748204789,
    "subsample_freq": 1,
    "colsample_bytree": 0.7801612571085694,
    "reg_alpha": 0.06570852882619103,
    "reg_lambda": 16.615800351804964,
    "n_estimators": 900,
    "n_jobs": -1,
    "verbose": -1,
}


def run_optuna_lgbm(
    fold_cache: List[Tuple[int, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]],
    y_dev: np.ndarray,
    groups_dev: np.ndarray,
    n_trials: int = 25,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Optuna hyperparameter search for Group A and Group B LightGBM experts."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tuned = {}

    for grp, base_default in [("A", DEFAULT_LGBM_A), ("B", DEFAULT_LGBM_B)]:
        sub_folds = []
        for _, tr_idx, va_idx, X_tr, X_va in fold_cache:
            m_tr = groups_dev[tr_idx] == grp
            m_va = groups_dev[va_idx] == grp
            X_t = np.ascontiguousarray(X_tr.to_numpy(dtype=np.float32)[m_tr][::4])
            y_t = np.ascontiguousarray(y_dev[tr_idx][m_tr][::4])
            X_v = np.ascontiguousarray(X_va.to_numpy(dtype=np.float32)[m_va][::2])
            y_v = np.ascontiguousarray(y_dev[va_idx][m_va][::2])
            sub_folds.append((X_t, y_t, X_v, y_v))

        def objective(trial: optuna.Trial) -> float:
            obj = trial.suggest_categorical("objective", ["regression_l1", "huber"])
            params = dict(
                objective=obj,
                n_estimators=550,
                learning_rate=trial.suggest_float("learning_rate", 0.025, 0.08, log=True),
                num_leaves=trial.suggest_int("num_leaves", 31, 200),
                min_child_samples=trial.suggest_int("min_child_samples", 120, 900),
                subsample=trial.suggest_float("subsample", 0.65, 0.95),
                subsample_freq=1,
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.55, 0.95),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
                max_bin=127,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            if obj == "huber":
                params["alpha"] = trial.suggest_float("huber_alpha", 1.0, 10.0)
            maes = []
            for X_t, y_t, X_v, y_v in sub_folds:
                m = LGBMRegressor(**params)
                m.fit(X_t, y_t, eval_set=[(X_v, y_v)], callbacks=[early_stopping(25, verbose=False)])
                p = np.clip(m.predict(X_v), 0.0, 100.0)
                maes.append(float(np.abs(p - y_v).mean()))
            return float(np.mean(maes))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        bp = dict(study.best_params)
        if "huber_alpha" in bp:
            bp["alpha"] = bp.pop("huber_alpha")
        merged = dict(base_default)
        merged.update(bp)
        merged["n_estimators"] = 900
        tuned[grp] = merged
        print(f"Optuna Group {grp} ({n_trials} trials): best MAE={study.best_value:.4f}", flush=True)

    return tuned["A"], tuned["B"]


def optimize_group_weights(
    y_true: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    groups: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Optimize non-negative convex ensemble weights separately for Group A and Group B."""
    keys = ["lgb", "xgb", "cat", "nn"]
    weights_out: Dict[str, Dict[str, float]] = {}

    for grp in ("A", "B"):
        mask = groups == grp
        y_g = y_true[mask]
        M = np.column_stack([preds_dict[k][mask] for k in keys])

        def loss(w: np.ndarray) -> float:
            w_pos = np.maximum(w, 0.0)
            w_pos = w_pos / (w_pos.sum() + 1e-12)
            return float(np.abs(M @ w_pos - y_g).mean())

        res = minimize(loss, np.array([0.25, 0.2, 0.15, 0.4]), method="Nelder-Mead")
        w_opt = np.maximum(res.x, 0.0)
        w_opt /= w_opt.sum() + 1e-12
        weights_out[grp] = {k: float(round(val, 4)) for k, val in zip(keys, w_opt)}
    return weights_out


def blend_with_group_weights(
    preds_dict: Dict[str, np.ndarray],
    p_group_b: np.ndarray,
    weights: Dict[str, Dict[str, float]],
) -> np.ndarray:
    keys = ["lgb", "xgb", "cat", "nn"]
    pred_a = sum(weights["A"][k] * preds_dict[k] for k in keys)
    pred_b = sum(weights["B"][k] * preds_dict[k] for k in keys)
    return np.clip((1.0 - p_group_b) * pred_a + p_group_b * pred_b, 0.0, 100.0)


def fit_two_expert_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    tr_grp: np.ndarray,
    params_a: Dict[str, Any],
    params_b: Dict[str, Any],
    X_va: pd.DataFrame | None = None,
    y_va: np.ndarray | None = None,
    va_grp: np.ndarray | None = None,
    seed: int = 42,
    fixed_trees_a: int | None = None,
    fixed_trees_b: int | None = None,
) -> Tuple[LGBMRegressor, LGBMRegressor]:
    pa = dict(params_a, random_state=seed)
    pb = dict(params_b, random_state=seed + 100)
    if fixed_trees_a is not None:
        pa["n_estimators"] = fixed_trees_a
    if fixed_trees_b is not None:
        pb["n_estimators"] = fixed_trees_b

    ma = LGBMRegressor(**pa)
    mb = LGBMRegressor(**pb)
    if X_va is not None and y_va is not None and va_grp is not None:
        ma.fit(
            X_tr[tr_grp == "A"],
            y_tr[tr_grp == "A"],
            eval_set=[(X_va[va_grp == "A"], y_va[va_grp == "A"])],
            callbacks=[early_stopping(45, verbose=False)],
        )
        mb.fit(
            X_tr[tr_grp == "B"],
            y_tr[tr_grp == "B"],
            eval_set=[(X_va[va_grp == "B"], y_va[va_grp == "B"])],
            callbacks=[early_stopping(45, verbose=False)],
        )
    else:
        ma.fit(X_tr[tr_grp == "A"], y_tr[tr_grp == "A"])
        mb.fit(X_tr[tr_grp == "B"], y_tr[tr_grp == "B"])
    return ma, mb


def fit_two_expert_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    tr_grp: np.ndarray,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    va_grp: np.ndarray | None = None,
    seed: int = 42,
    fixed_trees_a: int | None = None,
    fixed_trees_b: int | None = None,
) -> Tuple[XGBRegressor, XGBRegressor]:
    has_val = X_va is not None and y_va is not None and va_grp is not None
    pa = dict(
        objective="reg:absoluteerror",
        tree_method="hist",
        n_estimators=fixed_trees_a or 700,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=250,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=5.0,
        eval_metric="mae",
        random_state=seed,
        n_jobs=-1,
    )
    pb = dict(
        objective="reg:absoluteerror",
        tree_method="hist",
        n_estimators=fixed_trees_b or 600,
        learning_rate=0.035,
        max_depth=6,
        min_child_weight=350,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=3.0,
        reg_lambda=8.0,
        eval_metric="mae",
        random_state=seed + 100,
        n_jobs=-1,
    )
    if has_val:
        pa["early_stopping_rounds"] = 40
        pb["early_stopping_rounds"] = 40

    ma = XGBRegressor(**pa)
    mb = XGBRegressor(**pb)
    if has_val:
        ma.fit(X_tr[tr_grp == "A"], y_tr[tr_grp == "A"], eval_set=[(X_va[va_grp == "A"], y_va[va_grp == "A"])], verbose=False)
        mb.fit(X_tr[tr_grp == "B"], y_tr[tr_grp == "B"], eval_set=[(X_va[va_grp == "B"], y_va[va_grp == "B"])], verbose=False)
    else:
        ma.fit(X_tr[tr_grp == "A"], y_tr[tr_grp == "A"], verbose=False)
        mb.fit(X_tr[tr_grp == "B"], y_tr[tr_grp == "B"], verbose=False)
    return ma, mb


def fit_two_expert_cat(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    tr_grp: np.ndarray,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    va_grp: np.ndarray | None = None,
    seed: int = 42,
    fixed_trees_a: int | None = None,
    fixed_trees_b: int | None = None,
) -> Tuple[CatBoostRegressor, CatBoostRegressor]:
    has_val = X_va is not None and y_va is not None and va_grp is not None
    ma = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=fixed_trees_a or 1100,
        learning_rate=0.06,
        depth=7,
        l2_leaf_reg=5.0,
        random_seed=seed,
        thread_count=-1,
        verbose=False,
    )
    mb = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=fixed_trees_b or 900,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=8.0,
        random_seed=seed + 100,
        thread_count=-1,
        verbose=False,
    )
    if has_val:
        ma.fit(X_tr[tr_grp == "A"], y_tr[tr_grp == "A"], eval_set=(X_va[va_grp == "A"], y_va[va_grp == "A"]), early_stopping_rounds=45, verbose=False)
        mb.fit(X_tr[tr_grp == "B"], y_tr[tr_grp == "B"], eval_set=(X_va[va_grp == "B"], y_va[va_grp == "B"]), early_stopping_rounds=45, verbose=False)
    else:
        ma.fit(X_tr[tr_grp == "A"], y_tr[tr_grp == "A"], verbose=False)
        mb.fit(X_tr[tr_grp == "B"], y_tr[tr_grp == "B"], verbose=False)
    return ma, mb


def compute_curve_lut(df_dev: pd.DataFrame) -> Dict[str, Any]:
    """Compute reference |Ex|, |Ey| vs rust lookup table on dev files for live website plots."""
    df_grid = df_dev[np.isclose((df_dev["rust_pct"] * 10) % 20, 0)].copy()
    df_grid["mag_ex"] = np.hypot(df_grid["ex_re"], df_grid["ex_im"])
    df_grid["mag_ey"] = np.hypot(df_grid["ey_re"], df_grid["ey_im"])
    lut: Dict[str, Any] = {}
    for grp in ("A", "B"):
        sub = df_grid[df_grid["group"] == grp]
        angles = sorted(sub["angle_deg"].unique().tolist())
        rust_vals = sorted(sub["rust_pct"].unique().tolist())
        piv_ex = sub.groupby(["angle_deg", "rust_pct"])["mag_ex"].mean().unstack("rust_pct").reindex(index=angles, columns=rust_vals)
        piv_ey = sub.groupby(["angle_deg", "rust_pct"])["mag_ey"].mean().unstack("rust_pct").reindex(index=angles, columns=rust_vals)
        lut[grp] = {
            "angles_deg": [round(float(a), 1) for a in angles],
            "rust": [round(float(r), 1) for r in rust_vals],
            "mag_ex": np.round(piv_ex.to_numpy(), 4).tolist(),
            "mag_ey": np.round(piv_ey.to_numpy(), 4).tolist(),
        }
    return lut


def run_angle_holdout_check(
    df_dev: pd.DataFrame,
    params_a: Dict[str, Any],
    params_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate 30-degree angle sector holdout interpolation using Two-Expert LightGBM."""
    angles_dev = df_dev["angle_deg"].to_numpy()
    y_dev = df_dev["rust_pct"].to_numpy(dtype=np.float32)
    groups_dev = df_dev["group"].to_numpy()

    holdout_mask = np.zeros(len(df_dev), dtype=bool)
    for lo, hi in ANGLE_SECTORS:
        holdout_mask |= (angles_dev >= lo) & (angles_dev < hi)

    tr_df = df_dev.iloc[~holdout_mask]
    va_df = df_dev.iloc[holdout_mask]
    rt = ReferenceFieldTransformer(include_raw_angle=False).fit(tr_df, fit_group_clf=True)
    X_tr = rt.transform(tr_df, add_reference_features=True, add_group_prob=True)
    X_va = rt.transform(va_df, add_reference_features=True, add_group_prob=True)

    tr_grp = groups_dev[~holdout_mask]
    va_grp = groups_dev[holdout_mask]
    p_va = X_va["prob_group_b"].to_numpy()

    ma, mb = fit_two_expert_lgbm(
        X_tr, y_dev[~holdout_mask], tr_grp, params_a, params_b,
        X_va, y_dev[holdout_mask], va_grp, seed=42
    )
    pred = np.clip((1.0 - p_va) * ma.predict(X_va) + p_va * mb.predict(X_va), 0.0, 100.0)
    return compute_metrics(y_dev[holdout_mask], pred, groups=va_grp)


def run_lofo_lgbm(
    df_dev: pd.DataFrame,
    params_a: Dict[str, Any],
    params_b: Dict[str, Any],
    trees_a: int,
    trees_b: int,
) -> Dict[str, Any]:
    """Run 8-fold Leave-One-File-Out CV on dev files for Two-Expert LightGBM."""
    y_dev = df_dev["rust_pct"].to_numpy(dtype=np.float32)
    groups_dev = df_dev["group"].to_numpy()
    fids_dev = df_dev["file_id"].to_numpy()
    oof = np.zeros(len(df_dev), dtype=np.float32)

    for fid, tr_idx, va_idx in iter_lofo_folds(df_dev):
        tr_df = df_dev.iloc[tr_idx]
        va_df = df_dev.iloc[va_idx]
        rt = ReferenceFieldTransformer(include_raw_angle=False).fit(tr_df, fit_group_clf=True)
        X_tr = rt.transform(tr_df, add_reference_features=True, add_group_prob=True)
        X_va = rt.transform(va_df, add_reference_features=True, add_group_prob=True)
        p_va = X_va["prob_group_b"].to_numpy()

        ma, mb = fit_two_expert_lgbm(
            X_tr, y_dev[tr_idx], groups_dev[tr_idx], params_a, params_b,
            seed=42 + fid, fixed_trees_a=trees_a, fixed_trees_b=trees_b
        )
        oof[va_idx] = np.clip((1.0 - p_va) * ma.predict(X_va) + p_va * mb.predict(X_va), 0.0, 100.0)
        print(f"  [LOFO file {fid}] MAE={np.abs(oof[va_idx] - y_dev[va_idx]).mean():.4f}", flush=True)

    return compute_metrics(y_dev, oof, groups=groups_dev, file_ids=fids_dev)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Rust % Prediction Ensemble")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter search")
    parser.add_argument("--trials", type=int, default=20, help="Optuna trials per group")
    parser.add_argument("--nn-epochs", type=int, default=26, help="PyTorch ResNet epochs")
    args = parser.parse_args()

    t_all = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    df_dev, df_test = get_dev_and_test(df)
    y_dev = df_dev["rust_pct"].to_numpy(dtype=np.float32)
    groups_dev = df_dev["group"].to_numpy()
    fids_dev = df_dev["file_id"].to_numpy()
    angles_dev = df_dev["angle_deg"].to_numpy()

    y_test = df_test["rust_pct"].to_numpy(dtype=np.float32)
    groups_test = df_test["group"].to_numpy()
    fids_test = df_test["file_id"].to_numpy()
    angles_test = df_test["angle_deg"].to_numpy()

    # 1. Precompute leak-free per-fold features
    print("=== Step 1: Caching leak-free Stratified Group CV features ===", flush=True)
    fold_cache = []
    fold_indices = []
    for fold_idx, tr_idx, va_idx in iter_stratified_group_folds(df_dev):
        tr_df = df_dev.iloc[tr_idx]
        va_df = df_dev.iloc[va_idx]
        rt = ReferenceFieldTransformer(include_raw_angle=False).fit(tr_df, fit_group_clf=True)
        X_tr = rt.transform(tr_df, add_reference_features=True, add_group_prob=True)
        X_va = rt.transform(va_df, add_reference_features=True, add_group_prob=True)
        fold_cache.append((fold_idx, tr_idx, va_idx, X_tr, X_va))
        fold_indices.append((fold_idx, tr_idx, va_idx))
        np.save(WORK_DIR / f"X_tr_f{fold_idx}.npy", X_tr.to_numpy(dtype=np.float32))
        np.save(WORK_DIR / f"X_va_f{fold_idx}.npy", X_va.to_numpy(dtype=np.float32))

    feature_cols = list(fold_cache[0][3].columns)
    prob_col_idx = feature_cols.index("prob_group_b")

    # Also fit final ReferenceFieldTransformer on ALL dev files (never touching test files!)
    rt_final = ReferenceFieldTransformer(include_raw_angle=False).fit(df_dev, fit_group_clf=True)
    X_dev_full = rt_final.transform(df_dev, add_reference_features=True, add_group_prob=True)[feature_cols]
    X_test_full = rt_final.transform(df_test, add_reference_features=True, add_group_prob=True)[feature_cols]
    np.save(WORK_DIR / "X_dev_full.npy", X_dev_full.to_numpy(dtype=np.float32))
    np.save(WORK_DIR / "X_test_full.npy", X_test_full.to_numpy(dtype=np.float32))

    joblib.dump(
        {
            "y_dev": y_dev,
            "groups_dev": groups_dev,
            "fold_indices": fold_indices,
            "prob_col_idx": prob_col_idx,
        },
        WORK_DIR / "nn_meta.joblib",
    )

    # Check if Optuna JSON from prior run exists or --tune requested
    params_a, params_b = dict(DEFAULT_LGBM_A), dict(DEFAULT_LGBM_B)
    optuna_cache = MODELS_DIR / "oof_tmp" / "optuna_lgbm_best.json"
    if args.tune:
        params_a, params_b = run_optuna_lgbm(fold_cache, y_dev, groups_dev, n_trials=args.trials)
    elif optuna_cache.exists():
        with open(optuna_cache, "r", encoding="utf-8") as f:
            oc = json.load(f)
        for grp, target in [("A", params_a), ("B", params_b)]:
            if grp in oc:
                bp = dict(oc[grp])
                if "huber_alpha" in bp:
                    bp["alpha"] = bp.pop("huber_alpha")
                target.update(bp)
                target["n_estimators"] = 900
        print("Loaded Optuna-tuned LGBM parameters from cache.", flush=True)

    # 2. Train GBDTs on full 800k dev folds
    print("\n=== Step 2: Training GBDTs (LightGBM Base, LGBM Two-Expert, XGBoost, CatBoost) ===", flush=True)
    oof_lgb_base = np.zeros(len(df_dev), dtype=np.float32)
    oof_lgb = np.zeros(len(df_dev), dtype=np.float32)
    oof_xgb = np.zeros(len(df_dev), dtype=np.float32)
    oof_cat = np.zeros(len(df_dev), dtype=np.float32)
    oof_p_b = np.zeros(len(df_dev), dtype=np.float32)

    oof_q_lo = np.zeros(len(df_dev), dtype=np.float32)
    oof_q_hi = np.zeros(len(df_dev), dtype=np.float32)

    base_cols = list(compute_base_features(df_dev.iloc[:5], include_raw_angle=False).columns)
    lgb_trees_a, lgb_trees_b = [], []
    xgb_trees_a, xgb_trees_b = [], []
    cat_trees_a, cat_trees_b = [], []
    feat_imp_accum = np.zeros(len(feature_cols), dtype=np.float64)

    for fold_idx, tr_idx, va_idx, X_tr, X_va in fold_cache:
        t_f = time.time()
        y_tr, y_va = y_dev[tr_idx], y_dev[va_idx]
        tr_grp, va_grp = groups_dev[tr_idx], groups_dev[va_idx]
        p_va = X_va["prob_group_b"].to_numpy(dtype=np.float32)
        oof_p_b[va_idx] = p_va

        # Baseline single LGBM on base features only
        m_base = LGBMRegressor(
            objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=127,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=42 + fold_idx, n_jobs=-1, verbose=-1
        )
        m_base.fit(X_tr[base_cols], y_tr, eval_set=[(X_va[base_cols], y_va)], callbacks=[early_stopping(35, verbose=False)])
        oof_lgb_base[va_idx] = np.clip(m_base.predict(X_va[base_cols]), 0.0, 100.0)

        # Two-Expert Tuned LightGBM
        la, lb = fit_two_expert_lgbm(X_tr, y_tr, tr_grp, params_a, params_b, X_va, y_va, va_grp, seed=42 + fold_idx)
        oof_lgb[va_idx] = np.clip((1.0 - p_va) * la.predict(X_va) + p_va * lb.predict(X_va), 0.0, 100.0)
        lgb_trees_a.append(la.best_iteration_ or params_a["n_estimators"])
        lgb_trees_b.append(lb.best_iteration_ or params_b["n_estimators"])
        feat_imp_accum += 0.5 * (la.feature_importances_ / max(1, la.feature_importances_.sum()))
        feat_imp_accum += 0.5 * (lb.feature_importances_ / max(1, lb.feature_importances_.sum()))

        # Quantile LightGBM (0.05 and 0.95) for uncertainty intervals
        q_lo_a = LGBMRegressor(objective="quantile", alpha=0.05, n_estimators=500, learning_rate=0.05, num_leaves=95, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42+fold_idx, n_jobs=-1, verbose=-1)
        q_hi_a = LGBMRegressor(objective="quantile", alpha=0.95, n_estimators=500, learning_rate=0.05, num_leaves=95, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42+fold_idx, n_jobs=-1, verbose=-1)
        q_lo_b = LGBMRegressor(objective="quantile", alpha=0.05, n_estimators=400, learning_rate=0.04, num_leaves=47, min_child_samples=400, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42+fold_idx, n_jobs=-1, verbose=-1)
        q_hi_b = LGBMRegressor(objective="quantile", alpha=0.95, n_estimators=400, learning_rate=0.04, num_leaves=47, min_child_samples=400, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42+fold_idx, n_jobs=-1, verbose=-1)

        q_lo_a.fit(X_tr[tr_grp=="A"], y_tr[tr_grp=="A"], eval_set=[(X_va[va_grp=="A"], y_va[va_grp=="A"])], callbacks=[early_stopping(35, verbose=False)])
        q_hi_a.fit(X_tr[tr_grp=="A"], y_tr[tr_grp=="A"], eval_set=[(X_va[va_grp=="A"], y_va[va_grp=="A"])], callbacks=[early_stopping(35, verbose=False)])
        q_lo_b.fit(X_tr[tr_grp=="B"], y_tr[tr_grp=="B"], eval_set=[(X_va[va_grp=="B"], y_va[va_grp=="B"])], callbacks=[early_stopping(35, verbose=False)])
        q_hi_b.fit(X_tr[tr_grp=="B"], y_tr[tr_grp=="B"], eval_set=[(X_va[va_grp=="B"], y_va[va_grp=="B"])], callbacks=[early_stopping(35, verbose=False)])

        oof_q_lo[va_idx] = (1.0 - p_va) * q_lo_a.predict(X_va) + p_va * q_lo_b.predict(X_va)
        oof_q_hi[va_idx] = (1.0 - p_va) * q_hi_a.predict(X_va) + p_va * q_hi_b.predict(X_va)

        # Two-Expert XGBoost
        X_tr_np = X_tr.to_numpy(dtype=np.float32)
        X_va_np = X_va.to_numpy(dtype=np.float32)
        xa, xb = fit_two_expert_xgb(X_tr_np, y_tr, tr_grp, X_va_np, y_va, va_grp, seed=42 + fold_idx)
        oof_xgb[va_idx] = np.clip((1.0 - p_va) * xa.predict(X_va_np) + p_va * xb.predict(X_va_np), 0.0, 100.0)
        xgb_trees_a.append(xa.best_iteration + 1 if getattr(xa, "best_iteration", None) is not None else 500)
        xgb_trees_b.append(xb.best_iteration + 1 if getattr(xb, "best_iteration", None) is not None else 400)

        # Two-Expert CatBoost
        ca, cb = fit_two_expert_cat(X_tr_np, y_tr, tr_grp, X_va_np, y_va, va_grp, seed=42 + fold_idx)
        oof_cat[va_idx] = np.clip((1.0 - p_va) * ca.predict(X_va_np) + p_va * cb.predict(X_va_np), 0.0, 100.0)
        cat_trees_a.append(ca.get_best_iteration() + 1 if ca.get_best_iteration() is not None else 700)
        cat_trees_b.append(cb.get_best_iteration() + 1 if cb.get_best_iteration() is not None else 600)

        print(f"  [Fold {fold_idx} GBDTs] done in {time.time()-t_f:.1f}s | "
              f"LGB MAE={np.abs(oof_lgb[va_idx]-y_va).mean():.3f} | "
              f"XGB MAE={np.abs(oof_xgb[va_idx]-y_va).mean():.3f} | "
              f"CAT MAE={np.abs(oof_cat[va_idx]-y_va).mean():.3f}", flush=True)

    # Run PyTorch ResNet subprocess (MPS/CUDA) in clean process after GBDTs to avoid thread contention
    print("\n=== Step 3: Training Two-Expert PyTorch ResNet (MPS GPU subprocess) ===", flush=True)
    nn_proc = subprocess.run(
        [sys.executable, "-m", "src.train_nn_worker", "--work-dir", str(WORK_DIR), "--epochs", str(args.nn_epochs)],
        check=True,
    )
    nn_res = joblib.load(WORK_DIR / "nn_results.joblib")
    oof_nn = nn_res["oof_nn"]

    # 4. Optimize Ensemble Weights on OOF
    preds_oof = {"lgb": oof_lgb, "xgb": oof_xgb, "cat": oof_cat, "nn": oof_nn}
    weights = optimize_group_weights(y_dev, preds_oof, groups_dev)
    oof_ens = blend_with_group_weights(preds_oof, oof_p_b, weights)
    print(f"\nOptimized Group-Specific Ensemble Weights: {weights}", flush=True)

    # 5. Calibrate Conformalized Quantile Regression (CQR) for 90% coverage per group
    lo_ord = np.minimum(oof_q_lo, oof_q_hi)
    hi_ord = np.maximum(oof_q_lo, oof_q_hi)
    cqr_scores = np.maximum(lo_ord - y_dev, y_dev - hi_ord)
    cqr_q_a = float(np.quantile(cqr_scores[groups_dev == "A"], 0.90))
    cqr_q_b = float(np.quantile(cqr_scores[groups_dev == "B"], 0.90))
    # Also compute simple conformal residual radius for backup reporting
    abs_err_oof = np.abs(y_dev - oof_ens)
    rad_a = float(np.quantile(abs_err_oof[groups_dev == "A"], 0.90))
    rad_b = float(np.quantile(abs_err_oof[groups_dev == "B"], 0.90))

    cqr_margin = (1.0 - oof_p_b) * cqr_q_a + oof_p_b * cqr_q_b
    iv_lo_oof = np.clip(np.minimum(oof_ens, lo_ord - cqr_margin), 0.0, 100.0)
    iv_hi_oof = np.clip(np.maximum(oof_ens, hi_ord + cqr_margin), 0.0, 100.0)
    oof_coverage = float(((y_dev >= iv_lo_oof) & (y_dev <= iv_hi_oof)).mean())
    cov_a = float(((y_dev >= iv_lo_oof) & (y_dev <= iv_hi_oof))[groups_dev == "A"].mean())
    cov_b = float(((y_dev >= iv_lo_oof) & (y_dev <= iv_hi_oof))[groups_dev == "B"].mean())
    print(f"CQR 90% OOF Coverage: overall={oof_coverage:.3f}, GrpA={cov_a:.3f}, GrpB={cov_b:.3f}", flush=True)

    # 6. Compute CV metrics for every model
    m_base = compute_metrics(y_dev, oof_lgb_base, groups=groups_dev, file_ids=fids_dev, angles=angles_dev)
    m_lgb = compute_metrics(y_dev, oof_lgb, groups=groups_dev, file_ids=fids_dev, angles=angles_dev)
    m_xgb = compute_metrics(y_dev, oof_xgb, groups=groups_dev, file_ids=fids_dev, angles=angles_dev)
    m_cat = compute_metrics(y_dev, oof_cat, groups=groups_dev, file_ids=fids_dev, angles=angles_dev)
    m_nn = compute_metrics(y_dev, oof_nn, groups=groups_dev, file_ids=fids_dev, angles=angles_dev)
    m_ens = compute_metrics(y_dev, oof_ens, groups=groups_dev, file_ids=fids_dev, angles=angles_dev)

    # 7. LOFO (8-fold) + 30-deg Angle Holdout checks for primary LGBM Two-Expert
    avg_lgb_a = int(np.median(lgb_trees_a))
    avg_lgb_b = int(np.median(lgb_trees_b))
    print("\n=== Step 4: Leave-One-File-Out (8-fold) & 30-deg Angle Holdout ===", flush=True)
    m_lofo = run_lofo_lgbm(df_dev, params_a, params_b, avg_lgb_a, avg_lgb_b)
    m_angle_holdout = run_angle_holdout_check(df_dev, params_a, params_b)

    # 8. Train final GBDT experts on ALL dev data (800,800 rows) & evaluate ONCE on untouched test files (9, 10)
    print("\n=== Step 5: Training Final Models on All Dev Files & Evaluating Untouched Test Set ===", flush=True)
    X_dev_np = X_dev_full.to_numpy(dtype=np.float32)
    X_test_np = X_test_full.to_numpy(dtype=np.float32)

    final_lgb_a, final_lgb_b = fit_two_expert_lgbm(
        X_dev_full, y_dev, groups_dev, params_a, params_b,
        seed=42, fixed_trees_a=avg_lgb_a, fixed_trees_b=avg_lgb_b
    )
    final_xgb_a, final_xgb_b = fit_two_expert_xgb(
        X_dev_np, y_dev, groups_dev, seed=42,
        fixed_trees_a=int(np.median(xgb_trees_a)), fixed_trees_b=int(np.median(xgb_trees_b))
    )
    final_cat_a, final_cat_b = fit_two_expert_cat(
        X_dev_np, y_dev, groups_dev, seed=42,
        fixed_trees_a=int(np.median(cat_trees_a)), fixed_trees_b=int(np.median(cat_trees_b))
    )

    # Final quantile models on all dev data
    q_lo_a_fin = LGBMRegressor(objective="quantile", alpha=0.05, n_estimators=420, learning_rate=0.05, num_leaves=95, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42, n_jobs=-1, verbose=-1).fit(X_dev_full[groups_dev=="A"], y_dev[groups_dev=="A"])
    q_hi_a_fin = LGBMRegressor(objective="quantile", alpha=0.95, n_estimators=420, learning_rate=0.05, num_leaves=95, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42, n_jobs=-1, verbose=-1).fit(X_dev_full[groups_dev=="A"], y_dev[groups_dev=="A"])
    q_lo_b_fin = LGBMRegressor(objective="quantile", alpha=0.05, n_estimators=320, learning_rate=0.04, num_leaves=47, min_child_samples=400, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42, n_jobs=-1, verbose=-1).fit(X_dev_full[groups_dev=="B"], y_dev[groups_dev=="B"])
    q_hi_b_fin = LGBMRegressor(objective="quantile", alpha=0.95, n_estimators=320, learning_rate=0.04, num_leaves=47, min_child_samples=400, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42, n_jobs=-1, verbose=-1).fit(X_dev_full[groups_dev=="B"], y_dev[groups_dev=="B"])

    p_test_b = X_test_full["prob_group_b"].to_numpy(dtype=np.float32)
    test_lgb = np.clip((1.0 - p_test_b) * final_lgb_a.predict(X_test_full) + p_test_b * final_lgb_b.predict(X_test_full), 0.0, 100.0)
    test_xgb = np.clip((1.0 - p_test_b) * final_xgb_a.predict(X_test_np) + p_test_b * final_xgb_b.predict(X_test_np), 0.0, 100.0)
    test_cat = np.clip((1.0 - p_test_b) * final_cat_a.predict(X_test_np) + p_test_b * final_cat_b.predict(X_test_np), 0.0, 100.0)
    test_nn = nn_res["test_pred_nn"]

    test_ens = blend_with_group_weights(
        {"lgb": test_lgb, "xgb": test_xgb, "cat": test_cat, "nn": test_nn},
        p_test_b,
        weights,
    )
    m_test = compute_metrics(y_test, test_ens, groups=groups_test, file_ids=fids_test, angles=angles_test)

    # Check test 90% coverage
    tq_lo = (1.0 - p_test_b) * q_lo_a_fin.predict(X_test_full) + p_test_b * q_lo_b_fin.predict(X_test_full)
    tq_hi = (1.0 - p_test_b) * q_hi_a_fin.predict(X_test_full) + p_test_b * q_hi_b_fin.predict(X_test_full)
    t_margin = (1.0 - p_test_b) * cqr_q_a + p_test_b * cqr_q_b
    t_iv_lo = np.clip(np.minimum(test_ens, np.minimum(tq_lo, tq_hi) - t_margin), 0.0, 100.0)
    t_iv_hi = np.clip(np.maximum(test_ens, np.maximum(tq_lo, tq_hi) + t_margin), 0.0, 100.0)
    test_coverage = float(((y_test >= t_iv_lo) & (y_test <= t_iv_hi)).mean())

    # Feature importance summary
    feat_imp_norm = 100.0 * feat_imp_accum / max(1e-9, feat_imp_accum.sum())
    feature_importance = [
        {"feature": col, "importance": round(float(val), 3)}
        for col, val in sorted(zip(feature_cols, feat_imp_norm), key=lambda x: -x[1])
    ]

    # Comparison table
    model_comparison = [
        {"model": "Reported Baseline (LightGBM, 7/3 split)", "mae": 8.500, "rmse": 12.300, "r2": None, "mae_group_A": 5.800, "mae_group_B": 14.000, "highlight": False},
        {"model": "LightGBM Single (Base Features, Group-CV)", "mae": m_base["mae"], "rmse": m_base["rmse"], "r2": m_base["r2"], "mae_group_A": m_base["mae_group_A"], "mae_group_B": m_base["mae_group_B"], "highlight": False},
        {"model": "LightGBM Two-Expert (Optuna + Ref, Group-CV)", "mae": m_lgb["mae"], "rmse": m_lgb["rmse"], "r2": m_lgb["r2"], "mae_group_A": m_lgb["mae_group_A"], "mae_group_B": m_lgb["mae_group_B"], "highlight": False},
        {"model": "XGBoost Two-Expert (Hist L1 + Ref, Group-CV)", "mae": m_xgb["mae"], "rmse": m_xgb["rmse"], "r2": m_xgb["r2"], "mae_group_A": m_xgb["mae_group_A"], "mae_group_B": m_xgb["mae_group_B"], "highlight": False},
        {"model": "CatBoost Two-Expert (MAE + Ref, Group-CV)", "mae": m_cat["mae"], "rmse": m_cat["rmse"], "r2": m_cat["r2"], "mae_group_A": m_cat["mae_group_A"], "mae_group_B": m_cat["mae_group_B"], "highlight": False},
        {"model": "PyTorch ResNet Two-Expert (MPS, Group-CV)", "mae": m_nn["mae"], "rmse": m_nn["rmse"], "r2": m_nn["r2"], "mae_group_A": m_nn["mae_group_A"], "mae_group_B": m_nn["mae_group_B"], "highlight": False},
        {"model": "Final 4-Model Ensemble (Group-CV OOF)", "mae": m_ens["mae"], "rmse": m_ens["rmse"], "r2": m_ens["r2"], "mae_group_A": m_ens["mae_group_A"], "mae_group_B": m_ens["mae_group_B"], "highlight": True},
        {"model": "Final 4-Model Ensemble (Untouched Test Files 9 & 10)", "mae": m_test["mae"], "rmse": m_test["rmse"], "r2": m_test["r2"], "mae_group_A": m_test["mae_group_A"], "mae_group_B": m_test["mae_group_B"], "highlight": True},
    ]

    # Save experiment log CSV
    pd.DataFrame(model_comparison).to_csv(MODELS_DIR / "experiments.csv", index=False)

    # Save bundle
    bundle = {
        "transformer": rt_final,
        "feature_cols": feature_cols,
        "lgb_experts": {"A": final_lgb_a, "B": final_lgb_b},
        "xgb_experts": {"A": final_xgb_a, "B": final_xgb_b},
        "cat_experts": {"A": final_cat_a, "B": final_cat_b},
        "nn_experts": nn_res["nn_experts"],
        "weights": weights,
        "conformal_q90": {"A": rad_a, "B": rad_b, "cqr_A": cqr_q_a, "cqr_B": cqr_q_b},
        "quantile_models": {"A_low": q_lo_a_fin, "A_high": q_hi_a_fin, "B_low": q_lo_b_fin, "B_high": q_hi_b_fin},
        "curve_lut": compute_curve_lut(df_dev),
    }
    joblib.dump(bundle, MODELS_DIR / "model_bundle.joblib", compress=3)

    metrics_payload = {
        "model_comparison": model_comparison,
        "cv_ensemble": m_ens,
        "lofo_ensemble": m_lofo,
        "angle_holdout": m_angle_holdout,
        "final_test": m_test,
        "ensemble_weights": weights,
        "conformal_interval": {
            "oof_coverage": oof_coverage,
            "oof_coverage_A": cov_a,
            "oof_coverage_B": cov_b,
            "test_coverage": test_coverage,
            "cqr_margin_A": cqr_q_a,
            "cqr_margin_B": cqr_q_b,
            "residual_q90_A": rad_a,
            "residual_q90_B": rad_b,
        },
        "feature_importance": feature_importance,
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    np.savez_compressed(
        MODELS_DIR / "oof_predictions.npz",
        y_true=y_dev,
        y_pred_ensemble=oof_ens,
        y_pred_lgb=oof_lgb,
        y_pred_xgb=oof_xgb,
        y_pred_cat=oof_cat,
        y_pred_nn=oof_nn,
        groups=groups_dev,
        file_ids=fids_dev,
        test_y_true=y_test,
        test_y_pred=test_ens,
        test_groups=groups_test,
        test_file_ids=fids_test,
    )

    build_website_stats(
        df=df,
        metrics_payload=metrics_payload,
        y_true_oof=y_dev,
        y_pred_oof=oof_ens,
        groups_oof=groups_dev,
        out_path=MODELS_DIR / "stats.json",
    )

    shutil.rmtree(WORK_DIR, ignore_errors=True)
    shutil.rmtree(MODELS_DIR / "oof_tmp", ignore_errors=True)

    print("\n=== FINAL SUMMARY ===", flush=True)
    for row in model_comparison:
        print(f"  {row['model']:52s} | MAE={row['mae']:.3f} | RMSE={row['rmse']:.3f} | "
              f"A={row['mae_group_A']:.3f} | B={row['mae_group_B']:.3f}", flush=True)
    print(f"LOFO (8-fold LGBM Two-Expert): MAE={m_lofo['mae']:.3f}, RMSE={m_lofo['rmse']:.3f}, R2={m_lofo['r2']:.4f}", flush=True)
    print(f"30-deg Angle Holdout (LGBM Two-Expert): MAE={m_angle_holdout['mae']:.3f}, GrpA={m_angle_holdout['mae_group_A']:.3f}, GrpB={m_angle_holdout['mae_group_B']:.3f}", flush=True)
    print(f"Test 90% CQR Coverage: {test_coverage:.3f}", flush=True)
    print(f"Total training pipeline time: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
