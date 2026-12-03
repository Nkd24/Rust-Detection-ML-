"""Standalone subprocess worker for training Two-Expert PyTorch RustResNet on MPS/CUDA.

Running PyTorch in its own process avoids macOS OpenMP runtime conflicts with LightGBM/XGBoost
while saving pure-NumPy exported weights and OOF/test predictions to disk.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import joblib
import numpy as np

from src.nn_model import predict_resnet_numpy, train_resnet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=26)
    args = parser.parse_args()

    work_dir = args.work_dir
    meta = joblib.load(work_dir / "nn_meta.joblib")
    y_dev = meta["y_dev"]
    groups_dev = meta["groups_dev"]
    fold_indices = meta["fold_indices"]

    oof_nn = np.zeros(len(y_dev), dtype=np.float32)

    for fold_idx, tr_idx, va_idx in fold_indices:
        X_tr = np.load(work_dir / f"X_tr_f{fold_idx}.npy")
        X_va = np.load(work_dir / f"X_va_f{fold_idx}.npy")
        tr_grp = groups_dev[tr_idx]
        va_grp = groups_dev[va_idx]
        p_va = X_va[:, meta["prob_col_idx"]]

        exp_a, mae_a, ep_a = train_resnet(
            X_tr[tr_grp == "A"],
            y_dev[tr_idx][tr_grp == "A"],
            X_va[va_grp == "A"],
            y_dev[va_idx][va_grp == "A"],
            hidden_dim=192,
            n_blocks=2,
            dropout=0.10,
            lr=3e-3,
            epochs=args.epochs,
            batch_size=8192,
            noise_std=0.015,
            huber_beta=1.5,
            seed=42 + fold_idx,
        )
        exp_b, mae_b, ep_b = train_resnet(
            X_tr[tr_grp == "B"],
            y_dev[tr_idx][tr_grp == "B"],
            X_va[va_grp == "B"],
            y_dev[va_idx][va_grp == "B"],
            hidden_dim=128,
            n_blocks=2,
            dropout=0.15,
            lr=2e-3,
            epochs=args.epochs,
            batch_size=4096,
            noise_std=0.010,
            huber_beta=1.5,
            seed=142 + fold_idx,
        )
        pred_a = predict_resnet_numpy(exp_a, X_va)
        pred_b = predict_resnet_numpy(exp_b, X_va)
        oof_nn[va_idx] = (1.0 - p_va) * pred_a + p_va * pred_b
        print(f"  [NN Fold {fold_idx}] GrpA MAE={mae_a:.4f} (ep {ep_a}), GrpB MAE={mae_b:.4f} (ep {ep_b})", flush=True)

    # Train final NN experts on ALL dev data (splitting 10% pseudo-val or fixed epochs based on CV best epochs ~22)
    X_dev_full = np.load(work_dir / "X_dev_full.npy")
    X_test_full = np.load(work_dir / "X_test_full.npy")
    dev_grp = groups_dev

    exp_final_a, _, _ = train_resnet(
        X_dev_full[dev_grp == "A"],
        y_dev[dev_grp == "A"],
        hidden_dim=192,
        n_blocks=2,
        dropout=0.10,
        lr=3e-3,
        epochs=22,
        batch_size=8192,
        noise_std=0.015,
        huber_beta=1.5,
        seed=42,
    )
    exp_final_b, _, _ = train_resnet(
        X_dev_full[dev_grp == "B"],
        y_dev[dev_grp == "B"],
        hidden_dim=128,
        n_blocks=2,
        dropout=0.15,
        lr=2e-3,
        epochs=22,
        batch_size=4096,
        noise_std=0.010,
        huber_beta=1.5,
        seed=142,
    )

    p_test_b = X_test_full[:, meta["prob_col_idx"]]
    test_pred_a = predict_resnet_numpy(exp_final_a, X_test_full)
    test_pred_b = predict_resnet_numpy(exp_final_b, X_test_full)
    test_pred_nn = (1.0 - p_test_b) * test_pred_a + p_test_b * test_pred_b

    joblib.dump(
        {
            "oof_nn": oof_nn,
            "test_pred_nn": test_pred_nn,
            "test_pred_a": test_pred_a,
            "test_pred_b": test_pred_b,
            "nn_experts": {"A": exp_final_a, "B": exp_final_b},
        },
        work_dir / "nn_results.joblib",
    )
    print("Saved NN OOF & final exported experts.", flush=True)


if __name__ == "__main__":
    main()
