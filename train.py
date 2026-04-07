"""
train.py — Training pipeline for PHM-AP 2025 Tool Wear Challenge.

Usage:
    python src/train.py --data_root ./data --no_tsfresh --model gpr_multitarget_tuned --ard_select --label_mode gtwm
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import (
    datasets_to_cut_records, interpolate_wear_labels, load_all_training,
)
from src.evaluate import logo_cross_validate
from src.features import (
    add_taylor_features, add_window_features, build_feature_matrix,
    drop_correlated_features, impute_features, normalize_trajectory_features,
)
from src.models import (
    make_adaptive_gpr, make_adaptive_tuned_gpr, make_catboost_baseline,
    make_full_ensemble, make_gpr_ensemble4_blend, make_gpr_multi_adaptive,
    make_gpr_multi_blend, make_lgbm_baseline, make_lgbm_xgb_ridge_ensemble,
    make_multitarget_gpr, make_multitarget_gpr_robust, make_physics_gpr,
    make_tuned_multitarget_gpr, make_tuned_multitarget_gpr_adaptive,
    make_tuned_multitarget_gpr_robust, make_ridge_pipeline,
    make_stacking_ensemble, make_stacking_ensemble_with_gpr, make_stacking_v2,
    make_tuned_gpr, make_xgb_baseline,
)

DATA_CACHE_SCHEMA_VERSION = "v2"


def parse_args():
    p = argparse.ArgumentParser(description="PHM-AP 2025 training pipeline")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--downsample", type=int, default=5)
    p.add_argument("--no_tsfresh", action="store_true")
    p.add_argument("--no_catch22", action="store_true")
    p.add_argument("--no_wavelet", action="store_true")
    p.add_argument("--wavelet", type=str, default="db5")
    p.add_argument("--wavelet_level", type=int, default=5)
    p.add_argument("--no_window", action="store_true")
    p.add_argument("--window_size", type=int, default=5)
    p.add_argument("--tsfresh_downsample", type=int, default=5)
    p.add_argument("--monotonicity", action="store_true", default=True)
    p.add_argument("--no_monotonicity", dest="monotonicity", action="store_false")
    p.add_argument("--corr_threshold", type=float, default=0.95)
    p.add_argument("--mi_k", type=int, default=35)
    p.add_argument("--model", type=str, default="lgbm",
                   choices=["lgbm", "xgb", "ridge", "catboost", "ensemble", "ensemble4",
                            "stacking", "stacking_v2", "stacking_gpr", "gpr", "gpr_blend",
                            "gpr_adaptive", "gpr_tuned", "gpr_full", "gpr_multitarget",
                            "gpr_multitarget_robust", "gpr_multitarget_tuned",
                            "gpr_multitarget_robust_tuned", "gpr_multitarget_tuned_adaptive",
                            "gpr_multi_blend", "gpr_multi_adaptive", "all"])
    p.add_argument("--transductive", action="store_true", default=False)
    p.add_argument("--transductive_iters", type=int, default=3)
    p.add_argument("--transductive_sigma_threshold", type=float, default=2.0)
    p.add_argument("--checkpoint_dir", type=str, default="./artifacts/checkpoints")
    p.add_argument("--no_checkpoint", action="store_true")
    p.add_argument("--data_cache_dir", type=str, default="./artifacts/checkpoints")
    p.add_argument("--no_data_cache", action="store_true")
    p.add_argument("--interpolate", action="store_true", default=False)
    p.add_argument("--interp_weight", type=float, default=0.5)
    p.add_argument("--no_distance_weights", action="store_true", default=False)
    p.add_argument("--delta_wear", action="store_true", default=False)
    p.add_argument("--diagnose", action="store_true", default=False)
    p.add_argument("--normalize", action="store_true", default=False)
    p.add_argument("--huber_delta", type=float, default=0.0)
    p.add_argument("--ard_select", action="store_true", default=False)
    p.add_argument("--down_weight_folds", type=int, nargs="+", default=None)
    p.add_argument("--down_weight_factor", type=float, default=0.6)
    p.add_argument("--final_phase_weight", type=float, default=1.0)
    p.add_argument("--final_phase_clip_sigma", type=float, default=0.0)
    p.add_argument("--robust_irls_iters", type=int, default=2)
    p.add_argument("--robust_huber_delta", type=float, default=1.0)
    p.add_argument("--label_mode", type=str, default=None,
                   choices=["none", "pchip", "physics", "gtwm"])
    return p.parse_args()


def _build_checkpoint_path(checkpoint_dir, cut_records, args):
    sig = cut_records[["set_name", "cut_num", "wear"]].sort_values(["set_name", "cut_num"]).reset_index(drop=True)
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(sig, index=False).values.tobytes())
    for k in ["downsample", "no_tsfresh", "no_catch22", "no_wavelet", "wavelet",
              "wavelet_level", "no_window", "window_size", "tsfresh_downsample",
              "corr_threshold", "normalize", "interpolate", "no_distance_weights",
              "interp_weight", "delta_wear", "huber_delta"]:
        h.update(str(getattr(args, k, "")).encode())
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    return Path(checkpoint_dir) / f"features_{h.hexdigest()[:12]}.pkl"


def _build_data_cache_path(checkpoint_dir, training_root, args):
    h = hashlib.sha1()
    h.update(DATA_CACHE_SCHEMA_VERSION.encode())
    h.update(str(training_root.resolve()).encode())
    h.update(str(args.downsample).encode())
    for subdir in ["Controller_Data", "Sensor_Data"]:
        root = training_root / subdir
        if root.exists():
            for p in sorted(root.rglob("*")):
                if not p.is_file(): continue
                try:
                    st = p.stat()
                    h.update(p.relative_to(training_root).as_posix().encode())
                    h.update(str(st.st_size).encode())
                    h.update(str(st.st_mtime_ns).encode())
                except OSError:
                    pass
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    return Path(checkpoint_dir) / f"datasets_{h.hexdigest()[:12]}.pkl"


def main():
    args = parse_args()
    t_start = time.time()

    data_root = Path(args.data_root)
    training_root = data_root / "Training_Dataset"
    if not training_root.exists():
        print(f"ERROR: Training data not found at {training_root}", file=sys.stderr)
        print("val_score: -9999.0")
        sys.exit(1)

    # 1. Load data
    print("=" * 60)
    print("[1/4] Loading training data...")
    t0 = time.time()

    datasets = None
    cache_path = _build_data_cache_path(args.data_cache_dir, training_root, args)
    if not args.no_data_cache and cache_path.exists():
        try:
            with cache_path.open("rb") as f: datasets = pickle.load(f)
            print(f"Dataset cache restored in {time.time()-t0:.1f}s")
        except Exception:
            datasets = None

    if datasets is None:
        datasets = load_all_training(training_root, args.downsample, show_progress=False)
        if not args.no_data_cache:
            try:
                with cache_path.open("wb") as f: pickle.dump(datasets, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                pass

    print(f"Loaded {len(datasets)} training sets in {time.time()-t0:.1f}s")

    # 2. Build cut records
    print("[2/4] Building cut records...")
    cut_records = datasets_to_cut_records(datasets, include_sensor=True)

    label_mode = args.label_mode or ("pchip" if args.interpolate else "none")
    if label_mode == "pchip":
        cut_records = interpolate_wear_labels(cut_records, not args.no_distance_weights, args.interp_weight)
    elif label_mode == "physics":
        from src.data_loader import physics_pseudo_labels
        cut_records = physics_pseudo_labels(cut_records)
    elif label_mode == "gtwm":
        from src.data_loader import gtwm_pseudo_labels
        cut_records = gtwm_pseudo_labels(cut_records)

    labeled_mask = cut_records["wear"].notna()
    print(f"Labeled cuts: {labeled_mask.sum()}")

    # 3. Build features
    print("\n[3/4] Preparing features...")
    t0 = time.time()

    ckpt_path = _build_checkpoint_path(args.checkpoint_dir, cut_records[labeled_mask], args)
    X = y = groups = cut_nums = None

    if not args.no_checkpoint and ckpt_path.exists():
        with ckpt_path.open("rb") as f:
            p = pickle.load(f)
        X, y, groups, cut_nums = p["X"], p["y"], p["groups"], p["cut_nums"]
        feature_names = p["feature_names"]
        print(f"Feature checkpoint restored in {time.time()-t0:.1f}s")
    else:
        X_all, feature_names = build_feature_matrix(
            cut_records, use_tsfresh=not args.no_tsfresh, use_catch22=not args.no_catch22,
            use_wavelet=not args.no_wavelet, tsfresh_downsample=args.tsfresh_downsample,
            sensor_fs=25600.0 / args.downsample, wavelet=args.wavelet,
            wavelet_level=args.wavelet_level, verbose=True,
        )
        if args.normalize:
            X_all = normalize_trajectory_features(X_all, pd.Series(cut_records["set_name"].values))
        if not args.no_window:
            X_all["set_name"] = cut_records["set_name"].values
            X_all["cut_num"] = cut_records["cut_num"].values
            X_all = add_window_features(X_all, args.window_size)
            X_all = add_taylor_features(X_all)
            X_all = X_all.drop(columns=["set_name", "cut_num"], errors="ignore")
            feature_names = list(X_all.columns)

        X = X_all.iloc[labeled_mask.values].reset_index(drop=True)
        X = drop_correlated_features(X, args.corr_threshold)
        X = impute_features(X)
        y = cut_records.loc[labeled_mask, "wear"].values
        groups = cut_records.loc[labeled_mask, "set_name"].reset_index(drop=True)
        cut_nums = cut_records.loc[labeled_mask, "cut_num"].reset_index(drop=True)
        feature_names = list(X.columns)

        if not args.no_checkpoint:
            with ckpt_path.open("wb") as f:
                pickle.dump({"X": X, "y": y, "groups": groups, "cut_nums": cut_nums,
                             "feature_names": feature_names}, f)

    sample_weight = cut_records.loc[labeled_mask, "sample_weight"].values if "sample_weight" in cut_records.columns else None
    measured_mask = cut_records["is_measured"].loc[labeled_mask].values if "is_measured" in cut_records.columns else None

    delta_offsets = None
    if args.delta_wear:
        delta_offsets = {}
        g_arr = groups.values if hasattr(groups, "values") else groups
        c_arr = cut_nums.values if hasattr(cut_nums, "values") else cut_nums
        y = y.copy().astype(float)
        for traj in np.unique(g_arr):
            m = g_arr == traj
            first_idx = int(np.argmin(c_arr[m]))
            iw = float(y[m][first_idx])
            delta_offsets[traj] = iw
            y[m] -= iw

    # 4. Cross-validate
    print("\n[4/4] Running LOGO-CV...")

    down_weight_groups = None
    if args.down_weight_folds:
        down_weight_groups = [f"trainset_{f:02d}" for f in args.down_weight_folds]

    huber_delta = args.huber_delta
    model_registry = {
        "lgbm": lambda: make_lgbm_baseline(huber_delta=huber_delta),
        "xgb": make_xgb_baseline,
        "ridge": make_ridge_pipeline,
        "catboost": make_catboost_baseline,
        "ensemble": lambda: make_lgbm_xgb_ridge_ensemble(huber_delta=huber_delta),
        "ensemble4": lambda: make_full_ensemble(huber_delta=huber_delta),
        "stacking": lambda: make_stacking_ensemble(huber_delta=huber_delta),
        "stacking_v2": lambda: make_stacking_v2(huber_delta=huber_delta),
        "stacking_gpr": lambda: make_stacking_ensemble_with_gpr(huber_delta=huber_delta),
        "gpr": make_physics_gpr,
        "gpr_blend": make_gpr_ensemble4_blend,
        "gpr_adaptive": make_adaptive_gpr,
        "gpr_tuned": make_tuned_gpr,
        "gpr_full": make_adaptive_tuned_gpr,
        "gpr_multitarget": make_multitarget_gpr,
        "gpr_multitarget_robust": lambda: make_multitarget_gpr_robust(args.robust_irls_iters, args.robust_huber_delta),
        "gpr_multi_blend": make_gpr_multi_blend,
        "gpr_multi_adaptive": make_gpr_multi_adaptive,
        "gpr_multitarget_tuned": make_tuned_multitarget_gpr,
        "gpr_multitarget_tuned_adaptive": make_tuned_multitarget_gpr_adaptive,
        "gpr_multitarget_robust_tuned": lambda: make_tuned_multitarget_gpr_robust(irls_iters=args.robust_irls_iters, huber_delta=args.robust_huber_delta),
    }

    models_to_run = (["lgbm", "xgb", "ridge", "catboost", "ensemble", "ensemble4"]
                     if args.model == "all" else [args.model])

    all_results, best_results = {}, None
    for model_name in models_to_run:
        if len(models_to_run) > 1:
            print(f"\n--- Model: {model_name} ---")
        model = model_registry[model_name]()
        eff_mi = 0 if args.ard_select else args.mi_k

        if eff_mi == 0 and not args.ard_select:
            def _set_mc(m):
                if hasattr(m, "monotone_constraints"):
                    m.set_params(monotone_constraints=tuple(1 if c == "meta_cut_num" else 0 for c in feature_names))
            if hasattr(model, "estimators"):
                for _, sub in model.estimators: _set_mc(sub)
            else:
                _set_mc(model)

        results = logo_cross_validate(
            model, X, pd.Series(y), groups,
            apply_monotonicity=args.monotonicity, cut_num_col=cut_nums,
            sample_weight=sample_weight, measured_mask=measured_mask,
            delta_offsets=delta_offsets, mi_k=eff_mi, ard_select=args.ard_select,
            feature_names=feature_names if (eff_mi > 0 or args.ard_select) else None,
            down_weight_groups=down_weight_groups, down_weight_factor=args.down_weight_factor,
            final_phase_weight=args.final_phase_weight,
            final_phase_clip_sigma=args.final_phase_clip_sigma,
        )
        all_results[model_name] = results
        if best_results is None or results["mean_rmse"] < best_results["mean_rmse"]:
            best_results = results

    if len(models_to_run) > 1:
        print("\n" + "=" * 60)
        for name, r in all_results.items():
            print(f"{name:<10}  RMSE={r['mean_rmse']:.4f}  MAPE={r['mean_mape']:.2f}%  R²={r['mean_r2']:.4f}")

    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    print(f"val_rmse: {best_results['mean_rmse']:.4f}")
    print(f"val_mape: {best_results['mean_mape']:.4f}")
    print(f"val_r2: {best_results['mean_r2']:.4f}")
    print(f"val_score: {-best_results['mean_rmse']:.4f}")
    return best_results


if __name__ == "__main__":
    main()
