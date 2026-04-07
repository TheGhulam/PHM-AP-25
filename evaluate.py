"""
evaluate.py — LOGO cross-validation and competition metrics for the
PHM-AP 2025 Tool Wear Challenge.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut


# ---- Metrics ----------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100)


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {"rmse": rmse(y_true, y_pred), "mape": mape(y_true, y_pred), "r2": r2(y_true, y_pred)}


# ---- Monotonicity enforcement -----------------------------------------------

def enforce_monotonicity(cut_nums: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    ir = IsotonicRegression(increasing=True)
    return ir.fit_transform(cut_nums.astype(float), predictions.astype(float))


def _robust_clip_final_phase(
    cut_nums: np.ndarray, predictions: np.ndarray,
    clip_sigma: float, final_phase_start: int = 22,
) -> np.ndarray:
    if clip_sigma <= 0:
        return predictions
    cut_arr = cut_nums.astype(float)
    pred_arr = predictions.astype(float).copy()
    final_mask = cut_arr >= float(final_phase_start)
    if not np.any(final_mask):
        return pred_arr
    tail_vals = pred_arr[final_mask]
    if tail_vals.size < 2:
        return pred_arr
    median = float(np.median(tail_vals))
    mad = float(np.median(np.abs(tail_vals - median)))
    robust_std = 1.4826 * mad
    if robust_std <= 1e-12:
        robust_std = float(np.std(tail_vals))
    if robust_std <= 1e-12:
        return pred_arr
    lo = median - float(clip_sigma) * robust_std
    hi = median + float(clip_sigma) * robust_std
    pred_arr[final_mask] = np.clip(pred_arr[final_mask], lo, hi)
    return pred_arr


def enforce_monotonicity_with_final_phase_clip(
    cut_nums: np.ndarray, predictions: np.ndarray,
    final_phase_clip_sigma: float = 0.0, final_phase_start: int = 22,
) -> np.ndarray:
    clipped = _robust_clip_final_phase(cut_nums, predictions, final_phase_clip_sigma, final_phase_start)
    return enforce_monotonicity(cut_nums, clipped)


def enforce_monotonicity_per_trajectory(
    df: pd.DataFrame, set_col: str = "set_name",
    cut_col: str = "cut_num", pred_col: str = "pred",
) -> pd.DataFrame:
    df = df.copy()
    for _, group in df.groupby(set_col):
        idx = group.index
        df.loc[idx, pred_col] = enforce_monotonicity(group[cut_col].values, group[pred_col].values)
    return df


# ---- Fold-level helpers -----------------------------------------------------

def _apply_fold_monotone_constraints(model, feature_names: list) -> None:
    def _apply(m):
        try:
            if type(m).__name__ == "CatBoostRegressor":
                cut_idx = [i for i, col in enumerate(feature_names) if col == "meta_cut_num"]
                if cut_idx:
                    m.set_params(monotone_constraints={cut_idx[0]: 1})
                return
        except Exception:
            pass
        if hasattr(m, "set_params") and hasattr(m, "monotone_constraints"):
            mc = tuple(1 if col == "meta_cut_num" else 0 for col in feature_names)
            m.set_params(monotone_constraints=mc)

    if hasattr(model, "estimators"):
        for _, sub_m in model.estimators:
            _apply(sub_m)
    else:
        _apply(model)


def _transductive_loop(
    model, X_train, y_train, sw_train, base_fit_kwargs,
    X_eval, eval_cut_nums, eval_groups,
    n_iters, sigma_threshold, verbose=True,
) -> None:
    X_aug = X_train.copy() if hasattr(X_train, "copy") else X_train
    y_aug = y_train.copy()
    sw_aug = sw_train.copy() if sw_train is not None else None

    if hasattr(X_eval, "columns") and hasattr(X_aug, "columns"):
        X_eval = X_eval[list(X_aug.columns)]

    for iter_idx in range(n_iters):
        if hasattr(model, "predict_std"):
            preds_eval, stds_eval = model.predict_std(X_eval)
        else:
            preds_eval = model.predict(X_eval)
            stds_eval = np.full(len(preds_eval), float("inf"))

        preds_eval = preds_eval.copy()
        for grp in np.unique(eval_groups):
            grp_mask = eval_groups == grp
            preds_eval[grp_mask] = enforce_monotonicity(eval_cut_nums[grp_mask], preds_eval[grp_mask])

        confident_mask = stds_eval < sigma_threshold
        n_confident = int(confident_mask.sum())

        if verbose:
            print(f"  Transductive iter {iter_idx+1}/{n_iters}: "
                  f"{n_confident}/{len(preds_eval)} confident (σ < {sigma_threshold:.1f})")
        if n_confident == 0:
            break

        X_pseudo = X_eval.iloc[confident_mask] if hasattr(X_eval, "iloc") else X_eval[confident_mask]
        y_pseudo = preds_eval[confident_mask]

        X_aug = pd.concat([X_aug, X_pseudo], ignore_index=True)
        y_aug = np.concatenate([y_aug, y_pseudo])

        if sw_aug is not None:
            sw_aug = np.concatenate([sw_aug, np.full(n_confident, 0.3)])
            fit_kwargs = {**base_fit_kwargs, "sample_weight": sw_aug}
        else:
            fit_kwargs = base_fit_kwargs
        model.fit(X_aug, y_aug, **fit_kwargs)


# ---- Leave-One-Group-Out CV ------------------------------------------------

def logo_cross_validate(
    model, X: pd.DataFrame, y: pd.Series, groups: pd.Series,
    apply_monotonicity: bool = True,
    cut_num_col: Optional[pd.Series] = None,
    predict_fn: Optional[Callable] = None,
    fit_fn: Optional[Callable] = None,
    sample_weight: Optional[np.ndarray] = None,
    measured_mask: Optional[np.ndarray] = None,
    delta_offsets: Optional[dict] = None,
    mi_k: int = 0,
    ard_select: bool = False,
    feature_names: Optional[list] = None,
    transductive_X_eval: Optional[pd.DataFrame] = None,
    transductive_cut_nums: Optional[np.ndarray] = None,
    transductive_groups: Optional[np.ndarray] = None,
    transductive_iters: int = 3,
    transductive_sigma_threshold: float = 2.0,
    down_weight_groups: Optional[list[str]] = None,
    down_weight_factor: float = 0.6,
    final_phase_weight: float = 1.0,
    final_phase_clip_sigma: float = 0.0,
    verbose: bool = True,
) -> dict:
    """Leave-One-Group-Out cross-validation mirroring competition conditions."""
    logo = LeaveOneGroupOut()
    X_arr = X
    y_arr = y.values if hasattr(y, "values") else y
    groups_arr = groups.values if hasattr(groups, "values") else groups

    fold_results = []
    all_preds = []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X_arr, y_arr, groups_arr)):
        held_out_name = groups_arr[test_idx][0]
        X_train, X_test = X_arr.iloc[train_idx], X_arr.iloc[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]

        # Per-fold MI feature selection
        if feature_names is not None and mi_k > 0:
            from src.features import select_features_mutual_info
            X_train_df = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train, columns=feature_names)
            X_test_df = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, columns=feature_names)
            X_train_df = select_features_mutual_info(X_train_df, y_train, k=mi_k, verbose=False)
            selected_cols = list(X_train_df.columns)
            X_test_df = X_test_df[selected_cols]
            X_train, X_test = X_train_df, X_test_df
            _apply_fold_monotone_constraints(model, selected_cols)

        # Per-fold ARD feature selection
        elif feature_names is not None and ard_select:
            from src.features import select_features_ard
            X_train_df = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train, columns=feature_names)
            X_test_df = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, columns=feature_names)
            selected_cols = select_features_ard(X_train_df, y_train, verbose=(fold_idx == 0))
            X_train, X_test = X_train_df[selected_cols], X_test_df[selected_cols]
            _apply_fold_monotone_constraints(model, selected_cols)

        # Fit
        if fit_fn is not None:
            fit_fn(model, X_train, y_train)
        else:
            sw_train = sample_weight[train_idx] if sample_weight is not None else None

            if down_weight_groups:
                train_groups = groups_arr[train_idx]
                down_mask = np.isin(train_groups, down_weight_groups)
                if np.any(down_mask):
                    if sw_train is None:
                        sw_train = np.ones(len(train_idx), dtype=float)
                    else:
                        sw_train = sw_train.astype(float, copy=True)
                    sw_train[down_mask] *= float(down_weight_factor)

            if final_phase_weight != 1.0 and cut_num_col is not None:
                cut_arr = cut_num_col.values if hasattr(cut_num_col, "values") else cut_num_col
                final_mask = cut_arr[train_idx] >= 22
                if np.any(final_mask):
                    if sw_train is None:
                        sw_train = np.ones(len(train_idx), dtype=float)
                    else:
                        sw_train = sw_train.astype(float, copy=True)
                    sw_train[final_mask] *= float(final_phase_weight)

            fit_kwargs = {} if sw_train is None else {"sample_weight": sw_train}
            if getattr(model, "_needs_groups", False):
                fit_kwargs["groups"] = groups_arr[train_idx]
            model.fit(X_train, y_train, **fit_kwargs)

            if transductive_X_eval is not None and transductive_iters > 0:
                _transductive_loop(
                    model, X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train),
                    y_arr[train_idx], sw_train,
                    {k: v for k, v in fit_kwargs.items() if k != "sample_weight"},
                    transductive_X_eval, transductive_cut_nums, transductive_groups,
                    transductive_iters, transductive_sigma_threshold, verbose,
                )

        # Predict
        y_pred = predict_fn(model, X_test) if predict_fn else model.predict(X_test)

        if apply_monotonicity:
            cut_nums = cut_num_col.values[test_idx] if cut_num_col is not None else np.arange(len(y_pred))
            y_pred = enforce_monotonicity_with_final_phase_clip(cut_nums, y_pred, final_phase_clip_sigma)

        if delta_offsets is not None and held_out_name in delta_offsets:
            y_pred = y_pred + delta_offsets[held_out_name]

        if measured_mask is not None:
            y_test_eval = y_test[measured_mask[test_idx]]
            y_pred_eval = y_pred[measured_mask[test_idx]]
        else:
            y_test_eval, y_pred_eval = y_test, y_pred

        metrics = compute_all_metrics(y_test_eval, y_pred_eval)
        if verbose:
            print(f"Fold {fold_idx+1}/6 ({held_out_name}): "
                  f"RMSE={metrics['rmse']:.4f}  MAPE={metrics['mape']:.2f}%  R²={metrics['r2']:.4f}")

        fold_results.append({"fold": fold_idx, "set_name": held_out_name, **metrics})

        cut_nums_fold = cut_num_col.values[test_idx] if cut_num_col is not None else np.arange(len(y_pred))
        for yt, yp, cn in zip(y_test, y_pred, cut_nums_fold):
            all_preds.append({"set_name": held_out_name, "cut_num": int(cn),
                              "y_true": float(yt), "y_pred": float(yp)})

    # Aggregate
    fold_df = pd.DataFrame(fold_results)
    mean_rmse, mean_mape, mean_r2 = fold_df["rmse"].mean(), fold_df["mape"].mean(), fold_df["r2"].mean()
    std_rmse, std_mape, std_r2 = fold_df["rmse"].std(), fold_df["mape"].std(), fold_df["r2"].std()

    fold_df["rank_rmse"] = fold_df["rmse"].rank()
    fold_df["rank_mape"] = fold_df["mape"].rank()
    fold_df["rank_r2"] = fold_df["r2"].rank(ascending=False)
    fold_df["composite"] = fold_df["rank_rmse"] + fold_df["rank_mape"] + fold_df["rank_r2"]
    composite_score = fold_df["composite"].sum()

    if verbose:
        print("\n" + "=" * 72)
        print(f"{'Fold':>4}  {'Dataset':<14}  {'RMSE':>8}  {'MAPE%':>8}  {'R²':>8}")
        print("-" * 72)
        for _, frow in fold_df.iterrows():
            print(f"{int(frow['fold'])+1:>4}  {frow['set_name']:<14}  "
                  f"{frow['rmse']:>8.4f}  {frow['mape']:>8.2f}  {frow['r2']:>8.4f}")
        print("-" * 72)
        print(f"{'Mean':>4}  {'':14}  {mean_rmse:>8.4f}  {mean_mape:>8.2f}  {mean_r2:>8.4f}")
        print(f"{'±Std':>4}  {'':14}  {std_rmse:>8.4f}  {std_mape:>8.2f}  {std_r2:>8.4f}")
        print("=" * 72)
        print(f"Composite rank score={composite_score:.1f} (lower=better)")

    return {
        "fold_results": fold_results, "fold_df": fold_df,
        "mean_rmse": mean_rmse, "mean_mape": mean_mape, "mean_r2": mean_r2,
        "std_rmse": std_rmse, "std_mape": std_mape, "std_r2": std_r2,
        "composite_score": composite_score,
        "all_predictions": pd.DataFrame(all_preds),
    }


def evaluate_final_predictions(y_true: np.ndarray, y_pred: np.ndarray, label: str = "Full dataset") -> dict:
    metrics = compute_all_metrics(y_true, y_pred)
    print(f"{label}: RMSE={metrics['rmse']:.4f}  MAPE={metrics['mape']:.2f}%  R²={metrics['r2']:.4f}")
    return metrics


# ---- Submission CSV ---------------------------------------------------------

def make_submission_csv(
    predictions: dict[str, np.ndarray],
    first_available_cuts: Optional[dict[str, int]] = None,
    output_path: str = "/work/result.csv",
) -> pd.DataFrame:
    if first_available_cuts is None:
        first_available_cuts = {"evalset_01": 1, "evalset_02": 2, "evalset_03": 1}

    rows = []
    for set_name, preds in predictions.items():
        first_cut = first_available_cuts.get(set_name, 1)
        pred_start = first_cut + 1
        expected_len = 26 - first_cut
        if len(preds) != expected_len:
            raise ValueError(f"{set_name}: expected {expected_len} predictions, got {len(preds)}")
        for cut_num, pred in zip(range(pred_start, 27), preds):
            rows.append({"set_num": set_name, "cut_num": cut_num, "pred": float(pred)})

    submission = pd.DataFrame(rows, columns=["set_num", "cut_num", "pred"])
    submission.to_csv(output_path, index=False)
    print(f"Submission written to {output_path} ({len(submission)} rows)")
    return submission
