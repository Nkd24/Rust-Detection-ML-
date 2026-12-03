"""Standardized validation splits and evaluation metrics.

Guarantees zero row-level data leakage by always grouping by file_id (for unseen
experiment evaluation) or by contiguous 30-degree angle sectors (for angular
interpolation evaluation).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Untouched final holdout test files: one from Group A (10), one from Group B (9).
TEST_FILE_IDS: Tuple[int, ...] = (9, 10)
DEV_FILE_IDS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)

# 3-fold stratified Group CV on DEV_FILE_IDS: each validation fold contains both A and B files.
STRATIFIED_GROUP_FOLDS: List[Tuple[int, ...]] = [
    (1, 2, 5),  # 2 Group A + 1 Group B
    (3, 4, 7),  # 2 Group A + 1 Group B
    (6, 8),     # 1 Group A + 1 Group B
]

# 30-degree angle sectors for angular interpolation verification
ANGLE_SECTORS: List[Tuple[float, float]] = [
    (30.0, 60.0),
    (150.0, 180.0),
    (270.0, 300.0),
]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray | None = None,
    file_ids: np.ndarray | None = None,
    angles: np.ndarray | None = None,
) -> Dict[str, object]:
    """Compute comprehensive regression metrics including group, bin, and angle breakdowns."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 100.0)
    abs_err = np.abs(y_true - y_pred)

    res: Dict[str, object] = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "median_ae": float(np.median(abs_err)),
    }

    if groups is not None:
        groups_arr = np.asarray(groups)
        for g in ("A", "B"):
            mask = groups_arr == g
            if mask.any():
                res[f"mae_group_{g}"] = float(mean_absolute_error(y_true[mask], y_pred[mask]))
                res[f"rmse_group_{g}"] = float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])))
                res[f"r2_group_{g}"] = float(r2_score(y_true[mask], y_pred[mask]))

    if file_ids is not None:
        fids = np.asarray(file_ids)
        per_file = {}
        for fid in sorted(np.unique(fids).tolist()):
            mask = fids == fid
            per_file[int(fid)] = {
                "mae": float(mean_absolute_error(y_true[mask], y_pred[mask])),
                "rmse": float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))),
                "r2": float(r2_score(y_true[mask], y_pred[mask])),
            }
        res["per_file"] = per_file

    # Error by 10% rust bins
    rust_bins = []
    for lo in range(0, 100, 10):
        hi = lo + 10
        if hi == 100:
            mask = (y_true >= lo) & (y_true <= hi)
        else:
            mask = (y_true >= lo) & (y_true < hi)
        if mask.any():
            rust_bins.append(
                {
                    "bin": f"{lo}-{hi}",
                    "mae": float(mean_absolute_error(y_true[mask], y_pred[mask])),
                    "rmse": float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))),
                    "bias": float(np.mean(y_pred[mask] - y_true[mask])),
                }
            )
    res["by_rust_bin"] = rust_bins

    if angles is not None:
        ang_arr = np.asarray(angles, dtype=np.float64)
        ang_bins = []
        for lo in range(0, 360, 30):
            hi = lo + 30
            mask = (ang_arr >= lo) & (ang_arr < hi)
            if mask.any():
                ang_bins.append(
                    {
                        "sector": f"{lo}-{hi}",
                        "mae": float(mean_absolute_error(y_true[mask], y_pred[mask])),
                        "rmse": float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))),
                    }
                )
        res["by_angle_sector"] = ang_bins

    return res


def get_dev_and_test(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into development files (1..8) and untouched test files (9, 10)."""
    test_mask = df["file_id"].isin(TEST_FILE_IDS)
    return df[~test_mask].copy().reset_index(drop=True), df[test_mask].copy().reset_index(drop=True)


def iter_stratified_group_folds(df_dev: pd.DataFrame):
    """Yield (fold_idx, train_idx, val_idx) for the 3-fold stratified Group CV."""
    fids = df_dev["file_id"].to_numpy()
    for fold_idx, val_fids in enumerate(STRATIFIED_GROUP_FOLDS):
        val_mask = np.isin(fids, val_fids)
        train_idx = np.flatnonzero(~val_mask)
        val_idx = np.flatnonzero(val_mask)
        yield fold_idx, train_idx, val_idx


def iter_lofo_folds(df_dev: pd.DataFrame):
    """Yield (file_id, train_idx, val_idx) for Leave-One-File-Out CV across dev files."""
    fids = df_dev["file_id"].to_numpy()
    for fid in DEV_FILE_IDS:
        val_mask = fids == fid
        yield fid, np.flatnonzero(~val_mask), np.flatnonzero(val_mask)
