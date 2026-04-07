"""
predict.py — Final submission pipeline for PHM-AP 2025.

Two modes:
  A) Inference: load pre-trained model from --model_dir, predict eval sets.
  B) Full: train from scratch, then predict (for local testing).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import (
    datasets_to_cut_records, gtwm_pseudo_labels,
    load_all_eval, load_all_training,
)
from src.evaluate import enforce_monotonicity, logo_cross_validate, make_submission_csv
from src.features import (
    add_taylor_features, add_window_features, build_feature_matrix,
    drop_correlated_features, impute_features, select_features_ard,
)
from src.models import make_tuned_multitarget_gpr


def parse_args():
    p = argparse.ArgumentParser(description="PHM-AP 2025 prediction pipeline")
    p.add_argument("--eval_root", default=None)
    p.add_argument("--model_dir", default=None,
                   help="Pre-trained model directory (Docker inference mode)")
    p.add_argument("--data_root", default="/data")
    p.add_argument("--output_dir", default="/work")
    p.add_argument("--downsample", type=int, default=5)
    p.add_argument("--skip_cv", action="store_true")
    p.add_argument("--skip_plots", action="store_true")
    return p.parse_args()


def _build_features(cut_records, no_tsfresh=True, downsample=5, window=5):
    X_all, _ = build_feature_matrix(
        cut_records, use_tsfresh=not no_tsfresh, use_catch22=True, use_wavelet=True,
        tsfresh_downsample=5, sensor_fs=25600.0 / downsample,
        wavelet="db5", wavelet_level=5, verbose=True,
    )
    X_all["set_name"] = cut_records["set_name"].values
    X_all["cut_num"] = cut_records["cut_num"].values
    X_all = add_window_features(X_all, window=window)
    X_all = add_taylor_features(X_all)
    X_all = X_all.drop(columns=["set_name", "cut_num"], errors="ignore")
    return X_all, list(X_all.columns)


def _align_and_impute(X_eval, feature_names, imputer_medians):
    for col in feature_names:
        if col not in X_eval.columns:
            X_eval[col] = 0.0
    X_aligned = X_eval[feature_names].copy()
    for col in X_aligned.columns:
        if X_aligned[col].isna().any():
            X_aligned[col] = X_aligned[col].fillna(imputer_medians.get(col, 0.0))
    return X_aligned


def _predict_eval_sets(eval_datasets, eval_cut_records, X_eval_selected,
                       final_model, output_dir, skip_plots):
    predictions, first_available_cuts = {}, {}

    for ds in eval_datasets:
        set_name = ds["set_name"]
        known_wear_cuts = set(ds["wear"]["cut_num"].tolist()) if not ds["wear"].empty else set()
        all_cuts = sorted(ds["available_cuts"])
        first_cut = min(known_wear_cuts) if known_wear_cuts else all_cuts[0]
        first_available_cuts[set_name] = first_cut

        predict_cuts = [c for c in all_cuts if c > first_cut]
        set_mask = (eval_cut_records["set_name"] == set_name) & eval_cut_records["cut_num"].isin(predict_cuts)
        X_set = X_eval_selected.iloc[set_mask.values]

        raw_preds = final_model.predict(X_set)

        first_wear_rows = ds["wear"].loc[ds["wear"]["cut_num"] == first_cut, "wear"]
        if first_wear_rows.empty:
            first_wear_rows = ds["wear"]["wear"]
        first_wear = float(first_wear_rows.iloc[0])

        all_cn = np.array([first_cut] + list(eval_cut_records.loc[set_mask, "cut_num"].values))
        all_p = np.array([first_wear] + list(raw_preds))
        mono = enforce_monotonicity(all_cn, all_p)
        predictions[set_name] = mono[1:]

        print(f"  {set_name}: {len(mono)-1} predictions, "
              f"range [{mono[1:].min():.1f}, {mono[1:].max():.1f}] µm")

    make_submission_csv(predictions, first_available_cuts, str(output_dir / "result.csv"))

    if not skip_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, len(eval_datasets), figsize=(6 * len(eval_datasets), 5))
            if len(eval_datasets) == 1: axes = [axes]
            for ax, ds in zip(axes, eval_datasets):
                sn = ds["set_name"]
                fc = first_available_cuts[sn]
                fw_rows = ds["wear"].loc[ds["wear"]["cut_num"] == fc, "wear"]
                fw = float(fw_rows.iloc[0]) if not fw_rows.empty else float(ds["wear"]["wear"].iloc[0])
                pcs = list(range(fc + 1, 27))
                ax.scatter([fc], [fw], color="tab:green", zorder=5, label="Known")
                ax.plot([fc] + pcs, [fw] + list(predictions[sn]), "o-", color="tab:blue", label="Predicted")
                ax.set_title(sn); ax.set_xlabel("Cut"); ax.set_ylabel("VB (µm)")
                ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(output_dir / "predictions.png", dpi=150)
            plt.close(fig)
        except Exception as exc:
            print(f"[WARN] Plot failed: {exc}")

    return predictions


def run_inference_mode(args):
    t0 = time.time()
    model_dir, output_dir = Path(args.model_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_root = Path(args.eval_root) if args.eval_root else Path(args.data_root) / "Evaluation_Dataset"

    print("[1/4] Loading model artifacts...")
    with open(model_dir / "model.pkl", "rb") as f: final_model = pickle.load(f)
    with open(model_dir / "meta.pkl", "rb") as f: meta = pickle.load(f)

    feat_cols = meta["feature_names_after_corr_drop"]
    selected_cols = meta["selected_cols"]
    imputer_medians = meta["imputer_medians"]
    downsample = meta.get("downsample", args.downsample)
    window = meta.get("window", 5)

    print(f"\n[2/4] Loading eval data from {eval_root}...")
    eval_datasets = load_all_eval(eval_root, downsample, load_sensor=True, show_progress=False)

    print("\n[3/4] Extracting eval features...")
    eval_cr = datasets_to_cut_records(eval_datasets, include_sensor=True)
    eval_cr = gtwm_pseudo_labels(eval_cr)
    X_eval, _ = _build_features(eval_cr, downsample=downsample, window=window)
    X_eval = _align_and_impute(X_eval, feat_cols, imputer_medians)

    print("\n[4/4] Predicting...")
    _predict_eval_sets(eval_datasets, eval_cr, X_eval[selected_cols], final_model, output_dir, args.skip_plots)
    print(f"\nDone in {time.time()-t0:.1f}s")


def run_full_mode(args):
    t0 = time.time()
    data_root, output_dir = Path(args.data_root), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_root = data_root / "Training_Dataset"
    eval_root = Path(args.eval_root) if args.eval_root else data_root / "Evaluation_Dataset"

    print("[1/6] Loading training data...")
    train_datasets = load_all_training(training_root, args.downsample, show_progress=False)

    print("\n[2/6] Building cut records...")
    cut_records = datasets_to_cut_records(train_datasets, include_sensor=True)
    cut_records = gtwm_pseudo_labels(cut_records)
    labeled = cut_records["wear"].notna()

    print("\n[3/6] Extracting features...")
    X_all, feature_names = _build_features(cut_records, downsample=args.downsample)
    X = X_all.iloc[labeled.values].reset_index(drop=True)
    X = drop_correlated_features(X, 0.95)
    X = impute_features(X)
    y = cut_records.loc[labeled, "wear"].values
    groups = cut_records.loc[labeled, "set_name"].reset_index(drop=True)
    cut_nums = cut_records.loc[labeled, "cut_num"].reset_index(drop=True)
    sw = cut_records.loc[labeled, "sample_weight"].values if "sample_weight" in cut_records.columns else None
    mm = cut_records["is_measured"].loc[labeled].values if "is_measured" in cut_records.columns else None

    if not args.skip_cv:
        print("\n[4/6] Running LOGO-CV...")
        results = logo_cross_validate(
            make_tuned_multitarget_gpr(), X, pd.Series(y), groups,
            cut_num_col=cut_nums, sample_weight=sw, measured_mask=mm,
            ard_select=True, feature_names=list(X.columns),
        )
        (output_dir / "cv_metrics.json").write_text(json.dumps({
            "rmse": results["mean_rmse"], "mape": results["mean_mape"],
            "r2": results["mean_r2"]}, indent=2))

    print("\n[5/6] Training final model...")
    selected = select_features_ard(X, y, verbose=True)
    model = make_tuned_multitarget_gpr()
    kw = {} if sw is None else {"sample_weight": sw}
    model.fit(X[selected], y, **kw)

    if eval_root.exists():
        print("\n[6/6] Predicting eval...")
        eval_ds = load_all_eval(eval_root, args.downsample, show_progress=False)
        eval_cr = datasets_to_cut_records(eval_ds, include_sensor=True)
        eval_cr = gtwm_pseudo_labels(eval_cr)
        X_eval, _ = _build_features(eval_cr, downsample=args.downsample)
        for col in list(X.columns):
            if col not in X_eval.columns: X_eval[col] = 0.0
        X_eval = impute_features(X_eval[list(X.columns)])
        _predict_eval_sets(eval_ds, eval_cr, X_eval[selected], model, output_dir, args.skip_plots)

    print(f"\nDone in {time.time()-t0:.1f}s")


def main():
    args = parse_args()
    if args.model_dir:
        run_inference_mode(args)
    else:
        run_full_mode(args)


if __name__ == "__main__":
    main()
