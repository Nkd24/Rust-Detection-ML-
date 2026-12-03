"""Data preparation script: converts 20 raw Excel files into a tidy Parquet table.

Reads Ex_Field_1..10.xlsx and Ey_Field_1..10.xlsx from data/raw/, verifies exact
sheet dimensions, headers, and data integrity, performs group verification (Group A vs B),
and writes data/processed/data.parquet (1,001,000 rows).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import openpyxl
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/data.parquet")
SUMMARY_PATH = Path("data/processed/data_summary.json")

EXPECTED_ROWS = 102
EXPECTED_COLS = 2003
N_ANGLES = 100
N_RUST_LEVELS = 1001
N_FILES = 10


def _load_xlsx_matrix(filepath: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one Ex or Ey xlsx file using openpyxl read_only mode and assert layout.

    Returns:
        rust_values: float64 array of shape (1001,)
        re_block: float32 array of shape (100, 1001)
        im_block: float32 array of shape (100, 1001)
    """
    wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
    if "Sheet1" not in wb.sheetnames:
        raise ValueError(f"{filepath.name}: expected 'Sheet1', got {wb.sheetnames}")
    ws = wb["Sheet1"]

    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    if len(rows) != EXPECTED_ROWS:
        raise AssertionError(f"{filepath.name}: expected {EXPECTED_ROWS} rows, got {len(rows)}")
    if len(rows[0]) != EXPECTED_COLS:
        raise AssertionError(f"{filepath.name}: expected {EXPECTED_COLS} cols, got {len(rows[0])}")

    row0 = rows[0]
    row1 = rows[1]

    # Verify Row 0 label & rust values
    if str(row0[0]).strip() != "Rust %":
        raise AssertionError(f"{filepath.name}: expected row0[0] == 'Rust %', got {row0[0]!r}")

    rust_values = np.empty(N_RUST_LEVELS, dtype=np.float64)
    for i in range(N_RUST_LEVELS):
        c_re = 1 + 2 * i
        c_im = 2 + 2 * i
        raw_rust = row0[c_re]
        if raw_rust is None:
            raise AssertionError(f"{filepath.name}: missing rust label at col {c_re}")
        val = round(float(raw_rust), 1)
        expected_val = round(i * 0.1, 1)
        if abs(val - expected_val) > 1e-6:
            raise AssertionError(
                f"{filepath.name}: rust value mismatch at index {i}: got {raw_rust}, expected {expected_val}"
            )
        if row0[c_im] is not None:
            raise AssertionError(
                f"{filepath.name}: expected None/NaN at row0[{c_im}], got {row0[c_im]!r}"
            )
        if str(row1[c_re]).strip() != "Re" or str(row1[c_im]).strip() != "Im":
            raise AssertionError(
                f"{filepath.name}: expected ('Re', 'Im') at cols {c_re},{c_im}, "
                f"got ({row1[c_re]!r}, {row1[c_im]!r})"
            )
        rust_values[i] = expected_val

    # Verify col 0 in data rows is empty and convert data block to float32
    data_block = np.empty((N_ANGLES, 2 * N_RUST_LEVELS), dtype=np.float64)
    for r_idx in range(N_ANGLES):
        row = rows[2 + r_idx]
        if len(row) != EXPECTED_COLS:
            raise AssertionError(f"{filepath.name}: row {2 + r_idx} length {len(row)} != {EXPECTED_COLS}")
        if row[0] is not None:
            raise AssertionError(f"{filepath.name}: expected empty col 0 at row {2 + r_idx}, got {row[0]!r}")
        data_block[r_idx, :] = row[1:]

    if np.isnan(data_block).any():
        nan_count = int(np.isnan(data_block).sum())
        raise AssertionError(f"{filepath.name}: found {nan_count} NaNs in data block")

    re_block = data_block[:, 0::2].astype(np.float32)
    im_block = data_block[:, 1::2].astype(np.float32)
    return rust_values, re_block, im_block


def assign_groups_from_data(df: pd.DataFrame) -> Tuple[pd.Series, Dict[str, object]]:
    """Verify and assign Group A vs Group B by analysing file-level baselines & angle std.

    Uses K-Means (k=2) on per-file summary signatures at rust=0 and rust=100, then labels
    the higher-angle-std cluster as Group A and lower-angle-std cluster as Group B.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    file_stats = []
    for fid in range(1, N_FILES + 1):
        sub0 = df[(df["file_id"] == fid) & (df["rust_pct"] == 0.0)]
        sub100 = df[(df["file_id"] == fid) & (df["rust_pct"] == 100.0)]
        sub_all = df[df["file_id"] == fid]

        # Angle std across the 100 angles at rust=0
        std0 = float(
            np.mean([sub0["ex_re"].std(), sub0["ex_im"].std(), sub0["ey_re"].std(), sub0["ey_im"].std()])
        )
        # Mean values at rust=0 and rust=100
        mean0_ex_re = float(sub0["ex_re"].mean())
        mean0_ey_re = float(sub0["ey_re"].mean())
        std100 = float(
            np.mean([sub100["ex_re"].std(), sub100["ex_im"].std(), sub100["ey_re"].std(), sub100["ey_im"].std()])
        )
        mean100_ey_im = float(sub100["ey_im"].mean())
        overall_std = float(
            np.mean([sub_all["ex_re"].std(), sub_all["ex_im"].std(), sub_all["ey_re"].std(), sub_all["ey_im"].std()])
        )

        file_stats.append(
            {
                "file_id": fid,
                "rust0_mean_angle_std": std0,
                "rust100_mean_angle_std": std100,
                "overall_mean_std": overall_std,
                "rust0_ex_re_mean": mean0_ex_re,
                "rust0_ey_re_mean": mean0_ey_re,
                "rust100_ey_im_mean": mean100_ey_im,
            }
        )

    stats_df = pd.DataFrame(file_stats)
    feat_cols = ["rust0_mean_angle_std", "rust100_mean_angle_std", "rust0_ex_re_mean", "rust100_ey_im_mean"]
    X = StandardScaler().fit_transform(stats_df[feat_cols].values)
    labels = KMeans(n_clusters=2, random_state=42, n_init=20).fit_predict(X)
    stats_df["cluster"] = labels

    # Cluster with higher rust0_mean_angle_std is Group A
    c0_std = stats_df.loc[stats_df["cluster"] == 0, "rust0_mean_angle_std"].mean()
    c1_std = stats_df.loc[stats_df["cluster"] == 1, "rust0_mean_angle_std"].mean()
    group_a_cluster = 0 if c0_std > c1_std else 1
    stats_df["group"] = np.where(stats_df["cluster"] == group_a_cluster, "A", "B")

    group_map = dict(zip(stats_df["file_id"], stats_df["group"]))
    group_series = df["file_id"].map(group_map).astype("string")

    # Compute inter-file spread & duplicate checks
    checks: Dict[str, object] = {"per_file_stats": stats_df.drop(columns=["cluster"]).to_dict(orient="records")}
    for grp in ("A", "B"):
        fids = sorted([fid for fid, g in group_map.items() if g == grp])
        sub_g = df[df["file_id"].isin(fids)]
        # Pivot to (n_files, 100*1001) per channel to measure inter-file spread
        piv = sub_g.pivot(index="file_id", columns=["angle_deg", "rust_pct"], values="ex_re")
        inter_file_std = float(piv.std(axis=0, ddof=0).mean())
        piv0 = sub_g[sub_g["rust_pct"] == 0.0].pivot(index="file_id", columns="angle_deg", values="ex_re")
        rust0_inter_std = float(piv0.std(axis=0, ddof=0).max())
        piv100 = sub_g[sub_g["rust_pct"] == 100.0].pivot(index="file_id", columns="angle_deg", values="ex_re")
        rust100_inter_std = float(piv100.std(axis=0, ddof=0).max())
        checks[f"group_{grp}"] = {
            "file_ids": fids,
            "mean_inter_file_std_ex_re": inter_file_std,
            "max_inter_file_std_at_rust0": rust0_inter_std,
            "max_inter_file_std_at_rust100": rust100_inter_std,
        }

    # Check rust=0 vs rust=0.1 duplicate
    r0 = df[df["rust_pct"] == 0.0].sort_values(["file_id", "angle_deg"]).reset_index(drop=True)
    r01 = df[np.isclose(df["rust_pct"], 0.1)].sort_values(["file_id", "angle_deg"]).reset_index(drop=True)
    max_diff_0_01 = float(
        np.max(
            np.abs(
                r0[["ex_re", "ex_im", "ey_re", "ey_im"]].values
                - r01[["ex_re", "ex_im", "ey_re", "ey_im"]].values
            )
        )
    )
    checks["max_abs_diff_rust_0_vs_0_1"] = max_diff_0_01

    # Check adjacent rust difference (for rust >= 0.1)
    df_sorted = df.sort_values(["file_id", "angle_deg", "rust_pct"])
    channels = ["ex_re", "ex_im", "ey_re", "ey_im"]
    diffs = df_sorted.groupby(["file_id", "angle_deg"])[channels].diff().dropna()
    checks["mean_abs_adjacent_rust_diff"] = {c: float(diffs[c].abs().mean()) for c in channels}
    checks["overall_mean_abs_adjacent_rust_diff"] = float(diffs.abs().values.mean())
    checks["channel_ranges"] = {
        c: {"min": float(df[c].min()), "max": float(df[c].max()), "std": float(df[c].std())}
        for c in channels
    }
    return group_series, checks


def build_dataset(raw_dir: Path = RAW_DIR, out_path: Path = PROCESSED_PATH) -> pd.DataFrame:
    """Parse all 20 Excel files, verify integrity, assign groups, and save Parquet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames: List[pd.DataFrame] = []

    angles = np.round(np.arange(N_ANGLES, dtype=np.float64) * 3.6, 4).astype(np.float32)

    for fid in range(1, N_FILES + 1):
        ex_path = raw_dir / f"Ex_Field_{fid}.xlsx"
        ey_path = raw_dir / f"Ey_Field_{fid}.xlsx"
        if not ex_path.exists() or not ey_path.exists():
            raise FileNotFoundError(f"Missing files for file_id={fid}: {ex_path}, {ey_path}")

        rust_ex, ex_re, ex_im = _load_xlsx_matrix(ex_path)
        rust_ey, ey_re, ey_im = _load_xlsx_matrix(ey_path)
        if not np.allclose(rust_ex, rust_ey):
            raise AssertionError(f"Rust axes differ between Ex and Ey for file_id={fid}")

        rust_grid = np.tile(rust_ex.astype(np.float32), N_ANGLES)
        angle_grid = np.repeat(angles, N_RUST_LEVELS)

        df_file = pd.DataFrame(
            {
                "file_id": np.full(N_ANGLES * N_RUST_LEVELS, fid, dtype=np.int16),
                "angle_deg": angle_grid,
                "rust_pct": rust_grid,
                "ex_re": ex_re.reshape(-1),
                "ex_im": ex_im.reshape(-1),
                "ey_re": ey_re.reshape(-1),
                "ey_im": ey_im.reshape(-1),
            }
        )
        frames.append(df_file)
        print(f"Loaded file_id={fid:2d}: {len(df_file):,} rows verified.")

    df = pd.concat(frames, ignore_index=True)
    assert len(df) == N_FILES * N_ANGLES * N_RUST_LEVELS, f"Unexpected total rows: {len(df)}"
    assert not df.isna().any().any(), "Unexpected NaNs in concatenated dataframe"

    df["group"], checks = assign_groups_from_data(df)
    df.to_parquet(out_path, index=False)

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2)

    print("\n=== Dataset Verification Summary ===")
    print(f"Saved {len(df):,} rows to {out_path}")
    print(f"Group A files: {checks['group_A']['file_ids']} "
          f"(inter-file std ex_re={checks['group_A']['mean_inter_file_std_ex_re']:.5f}, "
          f"max diff @rust0={checks['group_A']['max_inter_file_std_at_rust0']:.6f}, "
          f"@rust100={checks['group_A']['max_inter_file_std_at_rust100']:.6f})")
    print(f"Group B files: {checks['group_B']['file_ids']} "
          f"(inter-file std ex_re={checks['group_B']['mean_inter_file_std_ex_re']:.5f}, "
          f"max diff @rust0={checks['group_B']['max_inter_file_std_at_rust0']:.6f}, "
          f"@rust100={checks['group_B']['max_inter_file_std_at_rust100']:.6f})")
    print(f"Max |rust=0 - rust=0.1|: {checks['max_abs_diff_rust_0_vs_0_1']:.6f}")
    print(f"Mean |adjacent rust diff|: {checks['overall_mean_abs_adjacent_rust_diff']:.5f}")
    for ch, stats in checks["channel_ranges"].items():
        print(f"  {ch}: [{stats['min']:.4f}, {stats['max']:.4f}], std={stats['std']:.4f}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw Ex/Ey xlsx files to Parquet.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_PATH)
    args = parser.parse_args()
    build_dataset(args.raw_dir, args.out)


if __name__ == "__main__":
    main()
