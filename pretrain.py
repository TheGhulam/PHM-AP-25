"""
pretrain.py — Generate model artifacts for Docker submission.

Run on the workstation:
    python scripts/pretrain.py --data_root /path/to/data --output_dir model_artifacts
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import datasets_to_cut_records, gtwm_pseudo_labels, load_all_training
from src.features import (
    add_taylor_features, add_window_features, build_feature_matrix,
    drop_correlated_features, impute_features, select_features_ard,
)
from src.models import make_tuned_multitarget_gpr


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="/data")
    p.add_argument("--output_dir", default="model_artifacts")
    p.add_argument("--downsample", type=int, default=5)
    p.add_argument("--window", type=int, default=5)
    return p.parse_args()


def _build_features(cut_records, downsample=5, window=5):
    X_all, _ = build_feature_matrix(
        cut_records, use_tsfresh=False, use_catch22=True, use_wavelet=True,
        tsfresh_downsample=5, sensor_fs=25600.0 / downsample,
        wavelet="db5", wavelet_level=5, verbose=True,
    )
    X_all["set_name"] = cut_records["set_name"].values
    X_all["cut_num"] = cut_records["cut_num"].values
    X_all = add_window_features(X_all, window=window)
    X_all = add_taylor_features(X_all)
    X_all = X_all.drop(columns=["set_name", "cut_num"], errors="ignore")
    return X_all, list(X_all.columns)


def main():
    args = parse_args()
    t0 = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_root = Path(args.data_root) / "Training_Dataset"

    print("[1/5] Loading training data...")
    datasets = load_all_training(training_root, args.downsample, show_progress=False)

    print("\n[2/5] Building cut records with GTWM pseudo-labels...")
    cut_records = datasets_to_cut_records(datasets, include_sensor=True)
    cut_records = gtwm_pseudo_labels(cut_records)
    labeled = cut_records["wear"].notna()

    print("\n[3/5] Extracting features...")
    X_all, all_names = _build_features(cut_records, args.downsample, args.window)
    X = X_all.iloc[labeled.values].reset_index(drop=True)
    X = drop_correlated_features(X, 0.95)
    feat_cols = list(X.columns)

    medians = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            v = X[col].median()
            medians[col] = float(v) if not np.isnan(v) else 0.0
    X = impute_features(X)

    y = cut_records.loc[labeled, "wear"].values
    groups = cut_records.loc[labeled, "set_name"].reset_index(drop=True)
    sw = cut_records.loc[labeled, "sample_weight"].values if "sample_weight" in cut_records.columns else None

    print("\n[4/5] ARD selection + training...")
    selected = select_features_ard(X, y, verbose=True)
    model = make_tuned_multitarget_gpr()
    kw = {"groups": groups}
    if sw is not None: kw["sample_weight"] = sw
    model.fit(X[selected], y, **kw)

    print("\n[5/5] Saving artifacts...")
    with open(output_dir / "model.pkl", "wb") as f:
        pickle.dump(model, f, protocol=4)
    with open(output_dir / "meta.pkl", "wb") as f:
        pickle.dump({
            "feature_names_all": all_names,
            "feature_names_after_corr_drop": feat_cols,
            "selected_cols": selected,
            "imputer_medians": medians,
            "downsample": args.downsample,
            "window": args.window,
        }, f, protocol=4)

    print(f"\nDone in {time.time()-t0:.1f}s. Artifacts in {output_dir}/")


if __name__ == "__main__":
    main()
