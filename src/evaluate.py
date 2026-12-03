"""Evaluation, plots, and precomputed website statistics generator.

Reads saved predictions, model metadata, and data.parquet to generate:
- models/stats.json (consumed by FastAPI /stats and the frontend Statistics page)
- models/plots/*.png (predicted vs true, residuals, error by rust/angle, feature importances)
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.validation import compute_metrics


DATA_PATH = Path("data/processed/data.parquet")
MODELS_DIR = Path("models")
PLOTS_DIR = MODELS_DIR / "plots"


def _histogram(values: np.ndarray, bins: int = 40, value_range=None) -> Dict[str, List[float]]:
    counts, edges = np.histogram(values, bins=bins, range=value_range)
    centers = ((edges[:-1] + edges[1:]) / 2.0).round(4).tolist()
    return {
        "centers": centers,
        "edges": np.round(edges, 4).tolist(),
        "counts": counts.astype(int).tolist(),
    }


def build_dataset_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute dataset overview, distributions, correlations, rust curves, and polar data."""
    channels = ["ex_re", "ex_im", "ey_re", "ey_im"]
    summary_table = {}
    distributions = {}

    for ch in channels:
        s = df[ch]
        summary_table[ch] = {
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "q05": round(float(s.quantile(0.05)), 4),
            "q95": round(float(s.quantile(0.95)), 4),
        }
        distributions[ch] = {
            "A": _histogram(df.loc[df["group"] == "A", ch].to_numpy(), bins=40),
            "B": _histogram(df.loc[df["group"] == "B", ch].to_numpy(), bins=40),
        }

    # Correlation matrix on a deterministic 100k sample
    df_sample = df.sample(n=min(100_000, len(df)), random_state=42).copy()
    df_sample["mag_ex"] = np.hypot(df_sample["ex_re"], df_sample["ex_im"])
    df_sample["mag_ey"] = np.hypot(df_sample["ey_re"], df_sample["ey_im"])
    df_sample["total_power"] = df_sample["mag_ex"] ** 2 + df_sample["mag_ey"] ** 2
    corr_cols = ["rust_pct", "angle_deg", "ex_re", "ex_im", "ey_re", "ey_im", "mag_ex", "mag_ey", "total_power"]
    corr_mat = df_sample[corr_cols].corr().round(3)

    # Signal vs Rust curves (every 2% rust for smooth compact JSON)
    df_rust_grid = df[np.isclose((df["rust_pct"] * 10) % 20, 0)].copy()
    signal_vs_rust: Dict[str, Dict[str, Any]] = {}
    for grp in ("A", "B"):
        sub = df_rust_grid[df_rust_grid["group"] == grp]
        grp_curves: Dict[str, Any] = {}
        for ch in channels:
            agg = sub.groupby("rust_pct")[ch].agg(["mean", "std"]).sort_index()
            grp_curves[ch] = {
                "rust": np.round(agg.index.to_numpy(), 1).tolist(),
                "mean": np.round(agg["mean"].to_numpy(), 5).tolist(),
                "std": np.round(agg["std"].to_numpy(), 5).tolist(),
            }
        signal_vs_rust[grp] = grp_curves

    # Polar plots at rust = 0, 25, 50, 75, 100
    df_mag = df[df["rust_pct"].isin([0.0, 25.0, 50.0, 75.0, 100.0])].copy()
    df_mag["mag_ex"] = np.hypot(df_mag["ex_re"], df_mag["ex_im"])
    df_mag["mag_ey"] = np.hypot(df_mag["ey_re"], df_mag["ey_im"])
    polar_data: Dict[str, Dict[str, Any]] = {}
    for grp in ("A", "B"):
        sub = df_mag[df_mag["group"] == grp]
        angles_sorted = sorted(sub["angle_deg"].unique().tolist())
        by_rust = {}
        for r in [0.0, 25.0, 50.0, 75.0, 100.0]:
            sr = sub[np.isclose(sub["rust_pct"], r)].groupby("angle_deg")[["mag_ex", "mag_ey"]].mean().reindex(angles_sorted)
            by_rust[str(int(r))] = {
                "mag_ex": np.round(sr["mag_ex"].to_numpy(), 4).tolist(),
                "mag_ey": np.round(sr["mag_ey"].to_numpy(), 4).tolist(),
            }
        polar_data[grp] = {
            "angles_deg": [round(float(a), 1) for a in angles_sorted],
            "by_rust": by_rust,
        }

    # Group comparison summary (inter-file std vs swing)
    group_info = {}
    for grp in ("A", "B"):
        sub = df[df["group"] == grp]
        s0 = sub[sub["rust_pct"] == 0.0].groupby("angle_deg")[channels].mean()
        s100 = sub[sub["rust_pct"] == 100.0].groupby("angle_deg")[channels].mean()
        swing = (s100 - s0).abs().mean()
        inter_std = sub.groupby(["angle_deg", "rust_pct"])[channels].std().mean()
        group_info[grp] = {
            "file_ids": sorted([int(x) for x in sub["file_id"].unique().tolist()]),
            "n_files": int(sub["file_id"].nunique()),
            "n_rows": int(len(sub)),
            "mean_swing_0_to_100": {c: round(float(swing[c]), 5) for c in channels},
            "mean_inter_file_std": {c: round(float(inter_std[c]), 5) for c in channels},
        }

    return {
        "overview": {
            "total_files": 20,
            "experiments": 10,
            "angles_per_experiment": 100,
            "rust_levels": 1001,
            "total_rows": int(len(df)),
            "angle_step_deg": 3.6,
            "rust_step_pct": 0.1,
            "rust_0_equals_0_1": True,
        },
        "groups": group_info,
        "channel_summary": summary_table,
        "distributions": distributions,
        "correlation": {
            "labels": corr_cols,
            "matrix": corr_mat.values.tolist(),
        },
        "signal_vs_rust": signal_vs_rust,
        "polar": polar_data,
    }


def save_diagnostic_plots(
    y_true_oof: np.ndarray,
    y_pred_oof: np.ndarray,
    groups_oof: np.ndarray,
    metrics_oof: Dict[str, Any],
    feature_importance: List[Dict[str, Any]],
    out_dir: Path = PLOTS_DIR,
) -> None:
    """Save static diagnostic PNG plots for reporting and offline inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_true_oof), size=min(15000, len(y_true_oof)), replace=False)

    # 1. Predicted vs True scatter (colored by Group A/B)
    fig, ax = plt.subplots(figsize=(7, 6))
    for grp, color in [("A", "#2563eb"), ("B", "#dc2626")]:
        m = groups_oof[idx] == grp
        ax.scatter(y_true_oof[idx][m], y_pred_oof[idx][m], s=6, alpha=0.25, color=color, label=f"Group {grp}")
    ax.plot([0, 100], [0, 100], "k--", lw=1.5, label="Ideal y=x")
    ax.set_xlabel("True Rust %")
    ax.set_ylabel("Predicted Rust % (OOF)")
    ax.set_title(f"Group-CV Predicted vs True (MAE={metrics_oof['mae']:.2f}, R2={metrics_oof['r2']:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "pred_vs_true.png", dpi=150)
    plt.close(fig)

    # 2. Residual histogram
    res = y_pred_oof - y_true_oof
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for grp, color in [("A", "#2563eb"), ("B", "#dc2626")]:
        ax.hist(res[groups_oof == grp], bins=50, density=True, alpha=0.45, color=color, label=f"Group {grp}")
    ax.axvline(0.0, color="black", linestyle="--", lw=1)
    ax.set_xlabel("Residual (Predicted - True Rust %)")
    ax.set_ylabel("Density")
    ax.set_title("Out-of-Fold Residual Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "residuals.png", dpi=150)
    plt.close(fig)

    # 3. Error by rust bin
    bins = metrics_oof["by_rust_bin"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([b["bin"] for b in bins], [b["mae"] for b in bins], color="#0ea5e9")
    ax.set_xlabel("Rust % Bin")
    ax.set_ylabel("MAE (Rust %)")
    ax.set_title("Group-CV MAE by Rust % Bin")
    fig.tight_layout()
    fig.savefig(out_dir / "mae_by_rust_bin.png", dpi=150)
    plt.close(fig)

    # 4. Top 18 feature importances
    top_fi = feature_importance[:18][::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([x["feature"] for x in top_fi], [x["importance"] for x in top_fi], color="#6366f1")
    ax.set_xlabel("Normalized Importance (%)")
    ax.set_title("Top 18 Features (Group-A + Group-B LGBM Experts)")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def build_website_stats(
    df: pd.DataFrame,
    metrics_payload: Dict[str, Any],
    y_true_oof: np.ndarray,
    y_pred_oof: np.ndarray,
    groups_oof: np.ndarray,
    out_path: Path = MODELS_DIR / "stats.json",
) -> Dict[str, Any]:
    """Assemble full stats.json for the website /stats endpoint and generate plots."""
    ds_stats = build_dataset_stats(df)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(y_true_oof), size=min(2500, len(y_true_oof)), replace=False)

    res = y_pred_oof - y_true_oof
    scatter_sample = {
        "y_true": np.round(y_true_oof[sample_idx], 2).tolist(),
        "y_pred": np.round(y_pred_oof[sample_idx], 2).tolist(),
        "group": groups_oof[sample_idx].tolist(),
    }
    residual_hist = {
        "all": _histogram(res, bins=45, value_range=(-60, 60)),
        "A": _histogram(res[groups_oof == "A"], bins=45, value_range=(-60, 60)),
        "B": _histogram(res[groups_oof == "B"], bins=45, value_range=(-60, 60)),
    }

    save_diagnostic_plots(
        y_true_oof=y_true_oof,
        y_pred_oof=y_pred_oof,
        groups_oof=groups_oof,
        metrics_oof=metrics_payload["cv_ensemble"],
        feature_importance=metrics_payload["feature_importance"],
    )

    stats_payload = {
        "dataset": ds_stats,
        "model": {
            "comparison": metrics_payload["model_comparison"],
            "cv_ensemble": metrics_payload["cv_ensemble"],
            "lofo_ensemble": metrics_payload.get("lofo_ensemble"),
            "angle_holdout": metrics_payload.get("angle_holdout"),
            "final_test": metrics_payload["final_test"],
            "conformal_interval": metrics_payload["conformal_interval"],
            "ensemble_weights": metrics_payload["ensemble_weights"],
            "feature_importance": metrics_payload["feature_importance"],
            "scatter_sample": scatter_sample,
            "residual_hist": residual_hist,
            "limitations": [
                "Group A (files 1, 2, 3, 4, 6, 10) has an irreducible inter-file measurement noise of ~0.03 per field channel (~12-15% of signal swing), placing a Bayes floor around ~4.8-5.0 MAE on unseen experiments.",
                "Group B (files 5, 7, 8, 9) exhibits a static background field (~0.18-0.23 std across angles) that is ~50x larger than the rust-induced signal swing (~0.004 across 0-100% rust), causing ~12.3 MAE on unseen Group B samples.",
                "Sharp angular scattering lobes occur near 45, 135, 225, and 315 degrees; predicting at completely unmeasured 30-degree sectors degrades accuracy (especially for Group B) compared to angles near the 3.6-degree calibration grid.",
                "Rust 0.0% and Rust 0.1% rows are identical in all 10 source experiments, so ultra-low rust (<0.2%) cannot be distinguished from 0%.",
                "Model predictions assume inputs originate from the same electromagnetic sensor setup and frequency range; out-of-range fields trigger a confidence warning.",
            ],
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats_payload, f)
    print(f"Saved website stats to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return stats_payload


if __name__ == "__main__":
    df_all = pd.read_parquet(DATA_PATH)
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    oof_npz = np.load(MODELS_DIR / "oof_predictions.npz", allow_pickle=False)
    build_website_stats(
        df=df_all,
        metrics_payload=metrics_data,
        y_true_oof=oof_npz["y_true"],
        y_pred_oof=oof_npz["y_pred_ensemble"],
        groups_oof=oof_npz["groups"],
    )
