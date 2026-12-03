"""Shared feature engineering pipeline for training and FastAPI inference.

All feature computations live here so training, offline evaluation, and live API
predictions execute the exact same transformations in float32.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


RAW_INPUT_COLS: Tuple[str, ...] = ("ex_re", "ex_im", "ey_re", "ey_im", "angle_deg")
CHANNEL_COLS: Tuple[str, ...] = ("ex_re", "ex_im", "ey_re", "ey_im")
EPS = np.float32(1e-6)


def compute_base_features(
    df: pd.DataFrame,
    include_raw_angle: bool = False,
) -> pd.DataFrame:
    """Compute physics-informed complex, polar, Stokes, and rotated-frame features.

    Args:
        df: DataFrame containing at least ex_re, ex_im, ey_re, ey_im, angle_deg.
        include_raw_angle: Whether to include raw angle_deg (wrapped to [0, 360)).

    Returns:
        DataFrame of float32 engineered features with aligned index.
    """
    ex_re = df["ex_re"].to_numpy(dtype=np.float32, copy=False)
    ex_im = df["ex_im"].to_numpy(dtype=np.float32, copy=False)
    ey_re = df["ey_re"].to_numpy(dtype=np.float32, copy=False)
    ey_im = df["ey_im"].to_numpy(dtype=np.float32, copy=False)
    angle_deg = np.mod(df["angle_deg"].to_numpy(dtype=np.float32, copy=False), np.float32(360.0))

    theta = np.deg2rad(angle_deg)
    sin_1 = np.sin(theta)
    cos_1 = np.cos(theta)
    sin_2 = np.sin(np.float32(2.0) * theta)
    cos_2 = np.cos(np.float32(2.0) * theta)
    sin_3 = np.sin(np.float32(3.0) * theta)
    cos_3 = np.cos(np.float32(3.0) * theta)
    sin_4 = np.sin(np.float32(4.0) * theta)
    cos_4 = np.cos(np.float32(4.0) * theta)

    # Magnitudes & phases
    mag_ex2 = ex_re * ex_re + ex_im * ex_im
    mag_ey2 = ey_re * ey_re + ey_im * ey_im
    mag_ex = np.sqrt(mag_ex2)
    mag_ey = np.sqrt(mag_ey2)

    arg_ex = np.arctan2(ex_im, ex_re)
    arg_ey = np.arctan2(ey_im, ey_re)
    sin_arg_ex = ex_im / (mag_ex + EPS)
    cos_arg_ex = ex_re / (mag_ex + EPS)
    sin_arg_ey = ey_im / (mag_ey + EPS)
    cos_arg_ey = ey_re / (mag_ey + EPS)

    total_power = mag_ex2 + mag_ey2
    mag_ratio_xy = mag_ex / (mag_ey + EPS)
    mag_ratio_yx = mag_ey / (mag_ex + EPS)
    mag_diff = mag_ex - mag_ey

    # Complex ratio ey / ex = (ey * conj(ex)) / (|ex|^2 + eps)
    cross_re = ex_re * ey_re + ex_im * ey_im          # Re(ex * conj(ey)) == Re(ey * conj(ex))
    cross_im_yx = ey_im * ex_re - ey_re * ex_im       # Im(ey * conj(ex))
    ratio_re = cross_re / (mag_ex2 + EPS)
    ratio_im = cross_im_yx / (mag_ex2 + EPS)
    ratio_mag = np.hypot(ratio_re, ratio_im)

    phase_diff = np.arctan2(np.sin(arg_ey - arg_ex), np.cos(arg_ey - arg_ex))
    sin_phase_diff = np.sin(phase_diff)
    cos_phase_diff = np.cos(phase_diff)

    # Stokes-style polarization parameters
    # S0 = total_power, S1 = |ex|^2 - |ey|^2, S2 = 2 Re(ex * conj(ey)), S3 = 2 Im(ex * conj(ey))
    stokes_s1 = mag_ex2 - mag_ey2
    stokes_s2 = np.float32(2.0) * cross_re
    stokes_s3 = np.float32(2.0) * (ex_im * ey_re - ex_re * ey_im)
    s0_safe = total_power + EPS
    stokes_s1_norm = stokes_s1 / s0_safe
    stokes_s2_norm = stokes_s2 / s0_safe
    stokes_s3_norm = stokes_s3 / s0_safe

    # Rotated-frame features:
    # E_par = ex * cos(theta) + ey * sin(theta)
    # E_perp = -ex * sin(theta) + ey * cos(theta)
    e_par_re = ex_re * cos_1 + ey_re * sin_1
    e_par_im = ex_im * cos_1 + ey_im * sin_1
    e_perp_re = -ex_re * sin_1 + ey_re * cos_1
    e_perp_im = -ex_im * sin_1 + ey_im * cos_1

    mag_e_par = np.hypot(e_par_re, e_par_im)
    mag_e_perp = np.hypot(e_perp_re, e_perp_im)
    sin_arg_e_par = e_par_im / (mag_e_par + EPS)
    cos_arg_e_par = e_par_re / (mag_e_par + EPS)
    sin_arg_e_perp = e_perp_im / (mag_e_perp + EPS)
    cos_arg_e_perp = e_perp_re / (mag_e_perp + EPS)
    par_perp_ratio = mag_e_par / (mag_e_perp + EPS)
    par_perp_diff = mag_e_par - mag_e_perp

    data: Dict[str, np.ndarray] = {
        "ex_re": ex_re,
        "ex_im": ex_im,
        "ey_re": ey_re,
        "ey_im": ey_im,
        "sin_1": sin_1,
        "cos_1": cos_1,
        "sin_2": sin_2,
        "cos_2": cos_2,
        "sin_3": sin_3,
        "cos_3": cos_3,
        "sin_4": sin_4,
        "cos_4": cos_4,
        "mag_ex": mag_ex,
        "mag_ey": mag_ey,
        "arg_ex": arg_ex,
        "arg_ey": arg_ey,
        "sin_arg_ex": sin_arg_ex,
        "cos_arg_ex": cos_arg_ex,
        "sin_arg_ey": sin_arg_ey,
        "cos_arg_ey": cos_arg_ey,
        "total_power": total_power,
        "mag_ratio_xy": mag_ratio_xy,
        "mag_ratio_yx": mag_ratio_yx,
        "mag_diff": mag_diff,
        "ratio_re": ratio_re,
        "ratio_im": ratio_im,
        "ratio_mag": ratio_mag,
        "phase_diff": phase_diff,
        "sin_phase_diff": sin_phase_diff,
        "cos_phase_diff": cos_phase_diff,
        "stokes_s1": stokes_s1,
        "stokes_s2": stokes_s2,
        "stokes_s3": stokes_s3,
        "stokes_s1_norm": stokes_s1_norm,
        "stokes_s2_norm": stokes_s2_norm,
        "stokes_s3_norm": stokes_s3_norm,
        "e_par_re": e_par_re,
        "e_par_im": e_par_im,
        "mag_e_par": mag_e_par,
        "sin_arg_e_par": sin_arg_e_par,
        "cos_arg_e_par": cos_arg_e_par,
        "e_perp_re": e_perp_re,
        "e_perp_im": e_perp_im,
        "mag_e_perp": mag_e_perp,
        "sin_arg_e_perp": sin_arg_e_perp,
        "cos_arg_e_perp": cos_arg_e_perp,
        "par_perp_ratio": par_perp_ratio,
        "par_perp_diff": par_perp_diff,
    }
    if include_raw_angle:
        data["angle_deg"] = angle_deg

    return pd.DataFrame(data, index=df.index, dtype=np.float32)


@dataclass
class ReferenceFieldTransformer:
    """Fits periodic angular reference splines for Group A & B on training files only,
    plus a lightweight Group A/B classifier on base features.

    Because the reference splines only summarize static baseline curves E(theta | rust=0)
    and E(theta | rust=100) from the training fold, transforming any angle in [0, 360)
    works smoothly at inference time without leaking validation/test files.
    """

    include_raw_angle: bool = False
    selected_features: Optional[List[str]] = None
    splines_: Dict[Tuple[str, float, str], CubicSpline] = field(default_factory=dict)
    group_clf_: object = None

    def fit(self, df_train: pd.DataFrame, fit_group_clf: bool = True) -> "ReferenceFieldTransformer":
        """Fit periodic cubic splines (at rust=0 and rust=100) and optional group classifier."""
        self.splines_ = {}
        for grp in ("A", "B"):
            sub_g = df_train[df_train["group"] == grp]
            if sub_g.empty:
                raise ValueError(f"Training fold is missing Group {grp} files.")
            for rust_val in (0.0, 100.0):
                sr = (
                    sub_g[np.isclose(sub_g["rust_pct"], rust_val)]
                    .groupby("angle_deg")[list(CHANNEL_COLS)]
                    .mean()
                    .sort_index()
                )
                angles = np.append(sr.index.to_numpy(dtype=np.float64), 360.0)
                for ch in CHANNEL_COLS:
                    vals = sr[ch].to_numpy(dtype=np.float64)
                    vals = np.append(vals, vals[0])
                    self.splines_[(grp, rust_val, ch)] = CubicSpline(angles, vals, bc_type="periodic")

        if fit_group_clf:
            from lightgbm import LGBMClassifier

            X_base = compute_base_features(df_train, include_raw_angle=self.include_raw_angle)
            y_grp = (df_train["group"] == "B").to_numpy(dtype=np.int32)
            # Subsample evenly across files for fast, accurate classifier fit
            step = max(1, len(X_base) // 120_000)
            clf = LGBMClassifier(
                n_estimators=120,
                num_leaves=31,
                learning_rate=0.05,
                subsample_for_bin=50000,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(X_base.iloc[::step], y_grp[::step])
            self.group_clf_ = clf

        return self

    def transform(
        self,
        df: pd.DataFrame,
        add_reference_features: bool = True,
        add_group_prob: bool = True,
    ) -> pd.DataFrame:
        """Transform raw inputs into the full feature DataFrame."""
        feats = compute_base_features(df, include_raw_angle=self.include_raw_angle)
        angles = np.mod(df["angle_deg"].to_numpy(dtype=np.float64, copy=False), 360.0)

        if add_group_prob and self.group_clf_ is not None:
            feats["prob_group_b"] = self.group_clf_.predict_proba(feats)[:, 1].astype(np.float32)

        if add_reference_features and self.splines_:
            ex_re = feats["ex_re"].to_numpy()
            ex_im = feats["ex_im"].to_numpy()
            ey_re = feats["ey_re"].to_numpy()
            ey_im = feats["ey_im"].to_numpy()
            raw_mat = [ex_re, ex_im, ey_re, ey_im]

            for grp in ("A", "B"):
                r0_vals = [self.splines_[(grp, 0.0, ch)](angles).astype(np.float32) for ch in CHANNEL_COLS]
                r100_vals = [self.splines_[(grp, 100.0, ch)](angles).astype(np.float32) for ch in CHANNEL_COLS]

                d0 = [obs - ref0 for obs, ref0 in zip(raw_mat, r0_vals)]
                d100 = [obs - ref100 for obs, ref100 in zip(raw_mat, r100_vals)]
                span = [ref100 - ref0 for ref0, ref100 in zip(r0_vals, r100_vals)]

                dist0 = np.sqrt(sum(x * x for x in d0) + np.float32(1e-12)).astype(np.float32)
                dist100 = np.sqrt(sum(x * x for x in d100) + np.float32(1e-12)).astype(np.float32)
                span_norm2 = sum(s * s for s in span) + np.float32(1e-10)
                proj = (sum(dx * s for dx, s in zip(d0, span)) / span_norm2).astype(np.float32)

                for ch, dx in zip(CHANNEL_COLS, d0):
                    feats[f"delta_{grp}0_{ch}"] = dx.astype(np.float32)

                feats[f"dist_{grp}0"] = dist0
                feats[f"dist_{grp}100"] = dist100
                feats[f"proj_{grp}"] = proj

            feats["log_dist_ratio_AB"] = np.log(
                (feats["dist_A0"].to_numpy() + np.float32(1e-6))
                / (feats["dist_B0"].to_numpy() + np.float32(1e-6))
            ).astype(np.float32)

        if self.selected_features is not None:
            missing = [c for c in self.selected_features if c not in feats.columns]
            if missing:
                raise KeyError(f"Missing expected features during transform: {missing}")
            return feats[self.selected_features]
        return feats
