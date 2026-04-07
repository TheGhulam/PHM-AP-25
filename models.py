"""
models.py — Model definitions for the PHM-AP 2025 Tool Wear Challenge.

Includes physics-informed GPR, multi-target GPR, gradient boosted trees,
ensemble methods, and Optuna-tuned variants.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ---- LightGBM ---------------------------------------------------------------

def make_lgbm_baseline(huber_delta: float = 0.0):
    from lightgbm import LGBMRegressor
    kwargs = dict(
        n_estimators=200, learning_rate=0.03, max_depth=3, num_leaves=5,
        min_child_samples=15, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=3.0,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    if huber_delta > 0:
        kwargs["objective"] = "huber"
        kwargs["huber_delta"] = huber_delta
    return LGBMRegressor(**kwargs)


def make_lgbm_pipeline():
    return Pipeline([("model", make_lgbm_baseline())])


# ---- XGBoost -----------------------------------------------------------------

def make_xgb_baseline():
    from xgboost import XGBRegressor
    return XGBRegressor(
        n_estimators=500, learning_rate=0.03, max_depth=4,
        subsample=0.8, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=1.0, random_state=42, n_jobs=-1, verbosity=0,
    )


# ---- Ridge -------------------------------------------------------------------

def make_ridge_pipeline():
    from sklearn.linear_model import Ridge
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])


# ---- CatBoost ----------------------------------------------------------------

def make_catboost_baseline():
    from catboost import CatBoostRegressor
    return CatBoostRegressor(
        iterations=500, learning_rate=0.03, depth=4,
        l2_leaf_reg=5.0, boosting_type="Ordered", random_seed=42, verbose=0,
    )


# ---- Monotonic wrapper -------------------------------------------------------

class MonotonicRegressionWrapper(BaseEstimator, RegressorMixin):
    def __init__(self, base_model, cut_num_col: str = "meta_cut_num"):
        self.base_model = base_model
        self.cut_num_col = cut_num_col

    def fit(self, X, y, **fit_params):
        self.base_model.fit(X, y, **fit_params)
        return self

    def predict(self, X):
        if isinstance(X, np.ndarray) and hasattr(self.base_model, "feature_names_in_"):
            X = pd.DataFrame(X, columns=self.base_model.feature_names_in_)
        raw = self.base_model.predict(X)
        if isinstance(X, pd.DataFrame) and self.cut_num_col in X.columns:
            ir = IsotonicRegression(increasing=True)
            return ir.fit_transform(X[self.cut_num_col].values.astype(float), raw.astype(float))
        return raw


# ---- Averaging ensemble ------------------------------------------------------

class AveragingEnsemble(BaseEstimator, RegressorMixin):
    def __init__(self, estimators: list, weights=None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y, **fit_params):
        import copy
        self._fitted = []
        for name, est in self.estimators:
            fitted = copy.deepcopy(est)
            if isinstance(fitted, Pipeline) and fit_params:
                last = fitted.steps[-1][0]
                fitted.fit(X, y, **{f"{last}__{k}": v for k, v in fit_params.items()})
            else:
                fitted.fit(X, y, **fit_params)
            self._fitted.append(fitted)
        return self

    def predict(self, X):
        preds = np.stack([e.predict(X) for e in self._fitted], axis=0)
        if self.weights is not None:
            return np.average(preds, axis=0, weights=self.weights)
        return preds.mean(axis=0)


def make_lgbm_xgb_ridge_ensemble(huber_delta: float = 0.0):
    return AveragingEnsemble(
        estimators=[("lgbm", make_lgbm_baseline(huber_delta=huber_delta)),
                    ("xgb", make_xgb_baseline()), ("ridge", make_ridge_pipeline())],
        weights=[0.4, 0.4, 0.2],
    )


def make_full_ensemble(huber_delta: float = 0.0):
    return AveragingEnsemble(
        estimators=[("lgbm", make_lgbm_baseline(huber_delta=huber_delta)),
                    ("xgb", make_xgb_baseline()), ("catboost", make_catboost_baseline()),
                    ("ridge", make_ridge_pipeline())],
        weights=[0.3, 0.3, 0.3, 0.1],
    )


# ---- Stacking ensemble -------------------------------------------------------

class StackingEnsemble(BaseEstimator, RegressorMixin):
    _needs_groups = True

    def __init__(self, base_estimators, meta_learner=None, n_inner_folds=5, scale_meta_features=False):
        self.base_estimators = base_estimators
        self.meta_learner = meta_learner
        self.n_inner_folds = n_inner_folds
        self.scale_meta_features = scale_meta_features

    def fit(self, X, y, groups=None, sample_weight=None):
        import copy
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import GroupKFold, KFold

        y_arr = y.values if hasattr(y, "values") else np.asarray(y)
        n = len(y_arr)

        self._meta = copy.deepcopy(self.meta_learner) if self.meta_learner else Ridge(alpha=1.0, positive=True)

        oof_preds = np.zeros((n, len(self.base_estimators)))
        if groups is not None:
            groups_arr = groups.values if hasattr(groups, "values") else np.asarray(groups)
            splits = list(GroupKFold(min(self.n_inner_folds, len(np.unique(groups_arr)))).split(X, y_arr, groups_arr))
        else:
            splits = list(KFold(self.n_inner_folds, shuffle=True, random_state=42).split(X, y_arr))

        for ft_idx, fv_idx in splits:
            X_ft = X.iloc[ft_idx] if hasattr(X, "iloc") else X[ft_idx]
            X_fv = X.iloc[fv_idx] if hasattr(X, "iloc") else X[fv_idx]
            sw = sample_weight[ft_idx] if sample_weight is not None else None
            for i, (name, est) in enumerate(self.base_estimators):
                e = copy.deepcopy(est)
                kw = {} if sw is None else {"sample_weight": sw}
                if isinstance(e, Pipeline) and kw:
                    kw = {f"{e.steps[-1][0]}__{k}": v for k, v in kw.items()}
                e.fit(X_ft, y_arr[ft_idx], **kw)
                oof_preds[fv_idx, i] = e.predict(X_fv)

        if self.scale_meta_features:
            self._meta_scaler = StandardScaler()
            oof_fit = self._meta_scaler.fit_transform(oof_preds)
        else:
            self._meta_scaler = None
            oof_fit = oof_preds
        self._meta.fit(oof_fit, y_arr)

        self._fitted_base = []
        for name, est in self.base_estimators:
            e = copy.deepcopy(est)
            kw = {} if sample_weight is None else {"sample_weight": sample_weight}
            if isinstance(e, Pipeline) and kw:
                kw = {f"{e.steps[-1][0]}__{k}": v for k, v in kw.items()}
            e.fit(X, y_arr, **kw)
            self._fitted_base.append(e)
        return self

    def predict(self, X):
        preds = np.stack([e.predict(X) for e in self._fitted_base], axis=1)
        if self._meta_scaler is not None:
            preds = self._meta_scaler.transform(preds)
        return self._meta.predict(preds)


def make_stacking_ensemble(huber_delta: float = 0.0):
    from sklearn.linear_model import Ridge
    return StackingEnsemble(
        base_estimators=[("lgbm", make_lgbm_baseline(huber_delta=huber_delta)),
                         ("xgb", make_xgb_baseline()), ("catboost", make_catboost_baseline()),
                         ("ridge", make_ridge_pipeline())],
        meta_learner=Ridge(alpha=1.0, positive=True), n_inner_folds=5,
    )


def make_stacking_v2(huber_delta: float = 0.0):
    from sklearn.linear_model import Ridge
    return StackingEnsemble(
        base_estimators=[("lgbm", make_lgbm_baseline(huber_delta=huber_delta)),
                         ("xgb", make_xgb_baseline()), ("catboost", make_catboost_baseline()),
                         ("ridge", make_ridge_pipeline())],
        meta_learner=Ridge(alpha=50.0, positive=True, fit_intercept=False),
        n_inner_folds=5, scale_meta_features=True,
    )


def make_stacking_ensemble_with_gpr(huber_delta: float = 0.0):
    from sklearn.linear_model import Ridge
    return StackingEnsemble(
        base_estimators=[("lgbm", make_lgbm_baseline(huber_delta=huber_delta)),
                         ("xgb", make_xgb_baseline()), ("catboost", make_catboost_baseline()),
                         ("ridge", make_ridge_pipeline()), ("gpr", make_physics_gpr())],
        meta_learner=Ridge(alpha=1.0, positive=True), n_inner_folds=5,
    )


# ---- Physics-informed GPR ---------------------------------------------------

class PhysicsGPR(BaseEstimator, RegressorMixin):
    """GPR with a Taylor tool-wear physics prior as the mean function.

    Fits VB = C * t^n to training labels, models residuals with a GP,
    then adds the mean back at prediction time.
    """

    def __init__(self, alpha=1.0, length_scale=5.0, n_restarts=5, nu=2.5):
        self.alpha = alpha
        self.length_scale = length_scale
        self.n_restarts = n_restarts
        self.nu = nu

    def _taylor(self, t, C, n):
        return C * np.power(np.maximum(t, 1e-6), n)

    def _taylor_3p(self, t, C, n, c):
        return C * np.power(np.maximum(t, 1e-6), n) + c

    def fit(self, X, y, **fit_params):
        from scipy.optimize import curve_fit
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = y.values if hasattr(y, "values") else np.asarray(y, dtype=float)
        sample_weight = fit_params.get("sample_weight", None)
        if sample_weight is not None:
            sample_weight = np.clip(np.asarray(sample_weight, dtype=float), 1e-6, None)

        cut_col = "meta_cut_num" if "meta_cut_num" in X_df.columns else None
        t = X_df[cut_col].values.astype(float) if cut_col else np.arange(1, len(y_arr) + 1, dtype=float)
        self.taylor_c_ = 0.0

        groups = fit_params.get("groups", None)
        if groups is not None:
            groups_arr = groups.values if hasattr(groups, "values") else np.asarray(groups)
            traj_C, traj_n, traj_c = {}, {}, {}
            for g in np.unique(groups_arr):
                mask = groups_arr == g
                t_g, y_g = t[mask], y_arr[mask]
                if len(y_g) < 3:
                    continue
                try:
                    fit_kw = {}
                    if sample_weight is not None:
                        fit_kw["sigma"] = 1.0 / np.sqrt(np.clip(sample_weight[mask], 1e-6, None))
                        fit_kw["absolute_sigma"] = True
                    popt, _ = curve_fit(
                        self._taylor_3p, t_g, y_g,
                        p0=[max(float(y_g.min()), 1.0), 0.5, 0.0],
                        bounds=([0, 0, -np.inf], [np.inf, 3.0, np.inf]),
                        maxfev=5000, **fit_kw,
                    )
                    traj_C[g], traj_n[g], traj_c[g] = float(popt[0]), float(popt[1]), float(popt[2])
                except Exception:
                    pass

            if traj_C:
                self.taylor_C_ = float(np.median(list(traj_C.values())))
                self.taylor_n_ = float(np.median(list(traj_n.values())))
                self.taylor_c_ = float(np.median(list(traj_c.values())))
                physics_mean = np.array([
                    self._taylor_3p(t[i], traj_C.get(groups_arr[i], self.taylor_C_),
                                    traj_n.get(groups_arr[i], self.taylor_n_),
                                    traj_c.get(groups_arr[i], self.taylor_c_))
                    for i in range(len(y_arr))
                ])
            else:
                groups = None

        if groups is None:
            try:
                fit_kw = {}
                if sample_weight is not None:
                    fit_kw["sigma"] = 1.0 / np.sqrt(sample_weight)
                popt, _ = curve_fit(self._taylor, t, y_arr, p0=[float(y_arr.mean()), 0.5],
                                    bounds=([0, 0], [np.inf, 3.0]), maxfev=5000, **fit_kw)
                self.taylor_C_, self.taylor_n_ = float(popt[0]), float(popt[1])
            except Exception:
                self.taylor_C_, self.taylor_n_ = float(y_arr.mean()), 0.0
            physics_mean = self._taylor(t, self.taylor_C_, self.taylor_n_)

        residuals = y_arr - physics_mean
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_df.fillna(0).values)

        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(self.length_scale, nu=self.nu, length_scale_bounds=(1e-3, 1e8))
            + WhiteKernel(1e-6, noise_level_bounds="fixed")
        )
        self._gpr = GaussianProcessRegressor(
            kernel=kernel, alpha=self.alpha, n_restarts_optimizer=self.n_restarts, normalize_y=True,
        )
        if sample_weight is not None:
            sw_norm = sample_weight / max(float(np.mean(sample_weight)), 1e-6)
            self._gpr.set_params(alpha=float(self.alpha) / np.clip(sw_norm, 1e-3, 1e3))
        self._gpr.fit(X_scaled, residuals)
        self._feature_names = list(X_df.columns)
        return self

    def predict(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self._feature_names)
        X_df = X_df[self._feature_names]
        cut_col = "meta_cut_num" if "meta_cut_num" in X_df.columns else None
        t = X_df[cut_col].values.astype(float) if cut_col else np.arange(1, len(X_df) + 1, dtype=float)
        physics_mean = self._taylor(t, self.taylor_C_, self.taylor_n_) + getattr(self, "taylor_c_", 0.0)
        return physics_mean + self._gpr.predict(self._scaler.transform(X_df.fillna(0).values))

    def predict_std(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self._feature_names)
        X_df = X_df[self._feature_names]
        cut_col = "meta_cut_num" if "meta_cut_num" in X_df.columns else None
        t = X_df[cut_col].values.astype(float) if cut_col else np.arange(1, len(X_df) + 1, dtype=float)
        physics_mean = self._taylor(t, self.taylor_C_, self.taylor_n_) + getattr(self, "taylor_c_", 0.0)
        res, std = self._gpr.predict(self._scaler.transform(X_df.fillna(0).values), return_std=True)
        return physics_mean + res, std


def make_physics_gpr():
    return PhysicsGPR(alpha=1.0, length_scale=5.0, n_restarts=5)


def make_gpr_ensemble4_blend(gpr_weight: float = 0.6):
    return AveragingEnsemble(
        estimators=[("gpr", make_physics_gpr()), ("ensemble4", make_full_ensemble())],
        weights=[gpr_weight, 1.0 - gpr_weight],
    )


# ---- Multi-target GPR -------------------------------------------------------

class MultiTargetGPR(BaseEstimator, RegressorMixin):
    """Trains GPR on raw VB, log(VB+1), and min-max normalised VB, then averages."""
    _needs_groups = True

    def __init__(self, alpha=1.0, length_scale=5.0, n_restarts=5, nu=2.5):
        self.alpha = alpha
        self.length_scale = length_scale
        self.n_restarts = n_restarts
        self.nu = nu

    def _make_gpr(self):
        return PhysicsGPR(alpha=self.alpha, length_scale=self.length_scale,
                          n_restarts=self.n_restarts, nu=self.nu)

    def fit(self, X, y, **fit_params):
        y_arr = y.values if hasattr(y, "values") else np.asarray(y, dtype=float)
        sw = fit_params.get("sample_weight", None)
        groups = fit_params.get("groups", None)
        base_kw = {} if sw is None else {"sample_weight": np.asarray(sw, dtype=float)}

        raw_kw = dict(base_kw)
        if groups is not None:
            raw_kw["groups"] = groups
        self._gpr_raw = self._make_gpr()
        self._gpr_raw.fit(X, y_arr, **raw_kw)

        self._gpr_log = self._make_gpr()
        self._gpr_log.fit(X, np.log1p(y_arr), **base_kw)

        self._vb_min, self._vb_max = float(y_arr.min()), float(y_arr.max())
        vb_range = self._vb_max - self._vb_min
        y_norm = (y_arr - self._vb_min) / vb_range if vb_range > 0 else np.zeros_like(y_arr)
        self._gpr_norm = self._make_gpr()
        self._gpr_norm.fit(X, y_norm, **base_kw)
        return self

    def predict(self, X):
        p_raw = self._gpr_raw.predict(X)
        p_log = np.expm1(self._gpr_log.predict(X))
        vb_range = self._vb_max - self._vb_min
        p_norm = self._gpr_norm.predict(X) * vb_range + self._vb_min if vb_range > 0 else np.full_like(p_raw, self._vb_min)
        return (p_raw + p_log + p_norm) / 3.0

    def predict_std(self, X):
        p_raw, s_raw = self._gpr_raw.predict_std(X)
        p_log_t, s_log = self._gpr_log.predict_std(X)
        p_log = np.expm1(p_log_t)
        p_norm_raw, s_norm = self._gpr_norm.predict_std(X)
        vb_range = self._vb_max - self._vb_min
        if vb_range > 0:
            p_norm = p_norm_raw * vb_range + self._vb_min
            s_norm = s_norm * vb_range
        else:
            p_norm = np.full_like(p_raw, self._vb_min)
        return (p_raw + p_log + p_norm) / 3.0, (s_raw + s_log + s_norm) / 3.0


def make_multitarget_gpr():
    return MultiTargetGPR()


# ---- Robust Multi-target GPR (IRLS) -----------------------------------------

class RobustMultiTargetGPR(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=1.0, length_scale=5.0, n_restarts=5, nu=2.5,
                 irls_iters=2, huber_delta=1.0, min_robust_weight=0.2):
        self.alpha = alpha
        self.length_scale = length_scale
        self.n_restarts = n_restarts
        self.nu = nu
        self.irls_iters = irls_iters
        self.huber_delta = huber_delta
        self.min_robust_weight = min_robust_weight

    def _make_base(self):
        return MultiTargetGPR(self.alpha, self.length_scale, self.n_restarts, self.nu)

    def _huber_weights(self, residuals, delta):
        med = float(np.median(residuals))
        mad = float(np.median(np.abs(residuals - med)))
        scale = 1.4826 * mad
        if scale <= 1e-12:
            scale = float(np.std(residuals))
        if scale <= 1e-12:
            return np.ones_like(residuals)
        z = np.abs(residuals) / max(float(delta) * scale, 1e-8)
        w = np.ones_like(z)
        w[z > 1.0] = 1.0 / z[z > 1.0]
        return np.clip(w, self.min_robust_weight, 1.0)

    def fit(self, X, y, **fit_params):
        y_arr = y.values if hasattr(y, "values") else np.asarray(y, dtype=float)
        base_sw = fit_params.get("sample_weight", np.ones_like(y_arr, dtype=float))
        base_sw = np.clip(np.asarray(base_sw, dtype=float), 1e-6, None)
        groups = fit_params.get("groups", None)

        robust_sw = np.ones_like(y_arr, dtype=float)
        for _ in range(max(int(self.irls_iters), 1)):
            self._model = self._make_base()
            kw = {"sample_weight": base_sw * robust_sw}
            if groups is not None:
                kw["groups"] = groups
            self._model.fit(X, y_arr, **kw)
            robust_sw = self._huber_weights(y_arr - self._model.predict(X), self.huber_delta)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_std(self, X):
        return self._model.predict_std(X) if hasattr(self._model, "predict_std") else (self.predict(X), np.zeros(len(X)))


def make_multitarget_gpr_robust(irls_iters=2, huber_delta=1.0):
    return RobustMultiTargetGPR(irls_iters=irls_iters, huber_delta=huber_delta)


# ---- Adaptive GPR (per-trajectory correction) --------------------------------

class AdaptivePhysicsGPR(BaseEstimator, RegressorMixin):
    """Wraps a base GPR and applies per-trajectory residual correction at inference."""
    _needs_groups = True

    def __init__(self, alpha=1.0, length_scale=5.0, n_restarts=5,
                 adaptation_weight=0.5, n_early_cuts=5, nu=2.5, base_estimator=None):
        self.alpha = alpha
        self.length_scale = length_scale
        self.n_restarts = n_restarts
        self.adaptation_weight = adaptation_weight
        self.n_early_cuts = n_early_cuts
        self.nu = nu
        self.base_estimator = base_estimator

    def fit(self, X, y, groups=None, **fit_params):
        import copy
        if self.base_estimator is not None:
            self._base_gpr = copy.deepcopy(self.base_estimator)
        else:
            self._base_gpr = PhysicsGPR(self.alpha, self.length_scale, self.n_restarts, self.nu)

        base_kw = dict(fit_params)
        if groups is not None and getattr(self._base_gpr, "_needs_groups", False):
            base_kw["groups"] = groups
        self._base_gpr.fit(X, y, **base_kw)

        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = y.values if hasattr(y, "values") else np.asarray(y, dtype=float)
        self._traj_profiles = {}
        self._cut_col = "meta_cut_num" if "meta_cut_num" in X_df.columns else None

        if groups is not None:
            groups_arr = groups.values if hasattr(groups, "values") else np.asarray(groups)
            y_pred_train = self._base_gpr.predict(X)

            raw_sigs = {}
            for traj in np.unique(groups_arr):
                mask = groups_arr == traj
                traj_X = X_df[mask]
                residuals = y_arr[mask] - y_pred_train[mask]
                cuts = traj_X[self._cut_col].values if self._cut_col else None

                if self._cut_col and cuts is not None:
                    early = traj_X[cuts <= self.n_early_cuts] if (cuts <= self.n_early_cuts).any() else traj_X
                else:
                    early = traj_X.iloc[:min(self.n_early_cuts, len(traj_X))]

                raw_sigs[traj] = {
                    "signature": early.select_dtypes(include=[np.number]).fillna(0).values.mean(axis=0),
                    "residuals": residuals, "cut_nums": cuts,
                }

            self._sig_scaler = StandardScaler().fit(np.array([v["signature"] for v in raw_sigs.values()]))

            for traj, info in raw_sigs.items():
                res_by_cut = {}
                if info["cut_nums"] is not None:
                    res_by_cut = {int(c): float(r) for c, r in zip(info["cut_nums"], info["residuals"])}
                self._traj_profiles[traj] = {
                    "residual_mean": float(np.mean(info["residuals"])),
                    "residual_by_cut": res_by_cut,
                    "signature_scaled": self._sig_scaler.transform(info["signature"].reshape(1, -1))[0],
                }

        self._feature_names = list(X_df.columns)
        return self

    def predict(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self._feature_names)
        y_pred = self._base_gpr.predict(X)

        if not self._traj_profiles or self.adaptation_weight == 0 or not hasattr(self, "_sig_scaler"):
            return y_pred

        cut_col = self._cut_col
        if cut_col:
            cuts = X_df[cut_col].values
            early = X_df[cuts <= self.n_early_cuts] if (cuts <= self.n_early_cuts).any() else X_df
        else:
            early = X_df.iloc[:min(self.n_early_cuts, len(X_df))]

        test_sig = self._sig_scaler.transform(
            early.select_dtypes(include=[np.number]).fillna(0).values.mean(axis=0).reshape(1, -1)
        )[0]

        eps = 1e-6
        raw_w = {}
        for traj, profile in self._traj_profiles.items():
            sig = profile["signature_scaled"]
            ml = min(len(test_sig), len(sig))
            raw_w[traj] = 1.0 / (float(np.sqrt(np.sum((test_sig[:ml] - sig[:ml]) ** 2))) + eps)
        total_w = sum(raw_w.values())
        weights = {k: v / total_w for k, v in raw_w.items()}

        correction = np.zeros(len(y_pred))
        cut_iter = cuts if cut_col else range(len(y_pred))
        for i, cn in enumerate(cut_iter):
            c = sum(w * p["residual_by_cut"].get(int(cn), p["residual_mean"])
                    for (traj, w), p in zip(weights.items(),
                                            (self._traj_profiles[t] for t in weights)))
            correction[i] = c

        return y_pred + self.adaptation_weight * correction

    def predict_std(self, X):
        if hasattr(self._base_gpr, "predict_std"):
            _, std = self._base_gpr.predict_std(X)
        else:
            std = np.zeros(len(X) if hasattr(X, "__len__") else 1)
        return self.predict(X), std


def make_adaptive_gpr(alpha=1.0, length_scale=5.0, adaptation_weight=0.5):
    return AdaptivePhysicsGPR(alpha=alpha, length_scale=length_scale,
                              n_restarts=5, adaptation_weight=adaptation_weight)


# ---- Tuned GPR (Optuna HPO) -------------------------------------------------

class TunedPhysicsGPR(BaseEstimator, RegressorMixin):
    _needs_groups = True

    def __init__(self, n_trials=50, n_inner_folds=5, adaptive=False, adaptation_weight=0.5):
        self.n_trials = n_trials
        self.n_inner_folds = n_inner_folds
        self.adaptive = adaptive
        self.adaptation_weight = adaptation_weight

    def fit(self, X, y, groups=None, **fit_params):
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            self._model = (AdaptivePhysicsGPR(adaptation_weight=self.adaptation_weight)
                           if self.adaptive else PhysicsGPR())
            if self.adaptive:
                self._model.fit(X, y, groups=groups)
            else:
                self._model.fit(X, y)
            return self

        from sklearn.model_selection import GroupKFold, KFold
        from sklearn.metrics import mean_squared_error

        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = y.values if hasattr(y, "values") else np.asarray(y, dtype=float)

        if groups is not None:
            groups_arr = groups.values if hasattr(groups, "values") else np.asarray(groups)
            splits = list(GroupKFold(min(self.n_inner_folds, len(np.unique(groups_arr)))).split(X_df, y_arr, groups_arr))
        else:
            splits = list(KFold(self.n_inner_folds, shuffle=True, random_state=42).split(X_df, y_arr))

        def objective(trial):
            a = trial.suggest_float("alpha", 0.1, 10.0, log=True)
            ls = trial.suggest_float("length_scale", 0.5, 100.0, log=True)
            nr = trial.suggest_int("n_restarts", 3, 10)
            nu = trial.suggest_categorical("nu", [1.5, 2.5])
            rmses = []
            for ti, vi in splits:
                gpr = PhysicsGPR(alpha=a, length_scale=ls, n_restarts=nr, nu=nu)
                try:
                    gpr.fit(X_df.iloc[ti], y_arr[ti])
                    rmses.append(float(np.sqrt(mean_squared_error(y_arr[vi], gpr.predict(X_df.iloc[vi])))))
                except Exception:
                    rmses.append(1000.0)
            return float(np.mean(rmses)) + 0.3 * float(np.std(rmses))

        study = optuna.create_study(direction="minimize")
        study.enqueue_trial({"alpha": 1.0, "length_scale": 5.0, "n_restarts": 5, "nu": 2.5})
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        best = study.best_params
        print(f"  Optuna best: alpha={best['alpha']:.4f}, length_scale={best['length_scale']:.4f}, "
              f"n_restarts={best['n_restarts']}, nu={best['nu']}")

        if self.adaptive:
            self._model = AdaptivePhysicsGPR(alpha=best["alpha"], length_scale=best["length_scale"],
                                             n_restarts=best["n_restarts"], nu=best["nu"],
                                             adaptation_weight=self.adaptation_weight)
            self._model.fit(X, y, groups=groups)
        else:
            self._model = PhysicsGPR(**{k: best[k] for k in ["alpha", "length_scale", "n_restarts", "nu"]})
            self._model.fit(X, y)
        self._best_params = best
        return self

    def predict(self, X): return self._model.predict(X)
    def predict_std(self, X):
        return self._model.predict_std(X) if hasattr(self._model, "predict_std") else (self.predict(X), np.zeros(len(X)))


def make_tuned_gpr(n_trials=50):
    return TunedPhysicsGPR(n_trials=n_trials)

def make_adaptive_tuned_gpr(n_trials=50, adaptation_weight=0.5):
    return TunedPhysicsGPR(n_trials=n_trials, adaptive=True, adaptation_weight=adaptation_weight)


# ---- Tuned Multi-target GPR -------------------------------------------------

class TunedMultiTargetGPR(BaseEstimator, RegressorMixin):
    _needs_groups = True

    def __init__(self, n_trials=100, n_inner_folds=5, robust=False,
                 irls_iters=2, huber_delta=1.0, variance_penalty=0.3):
        self.n_trials = n_trials
        self.n_inner_folds = n_inner_folds
        self.robust = robust
        self.irls_iters = irls_iters
        self.huber_delta = huber_delta
        self.variance_penalty = variance_penalty

    def _make_model(self, alpha, length_scale, n_restarts, nu, irls_iters=None, huber_delta=None):
        if self.robust:
            return RobustMultiTargetGPR(alpha=alpha, length_scale=length_scale,
                                        n_restarts=n_restarts, nu=nu,
                                        irls_iters=irls_iters or self.irls_iters,
                                        huber_delta=huber_delta or self.huber_delta)
        return MultiTargetGPR(alpha=alpha, length_scale=length_scale,
                              n_restarts=n_restarts, nu=nu)

    def fit(self, X, y, groups=None, **fit_params):
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            self._model = self._make_model(1.0, 5.0, 5, 2.5)
            kw = dict(fit_params)
            if groups is not None: kw["groups"] = groups
            self._model.fit(X, y, **kw)
            return self

        from sklearn.model_selection import GroupKFold, KFold
        from sklearn.metrics import mean_squared_error

        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = y.values if hasattr(y, "values") else np.asarray(y, dtype=float)

        if groups is not None:
            groups_arr = groups.values if hasattr(groups, "values") else np.asarray(groups)
            splits = list(GroupKFold(min(self.n_inner_folds, len(np.unique(groups_arr)))).split(X_df, y_arr, groups_arr))
        else:
            groups_arr = None
            splits = list(KFold(self.n_inner_folds, shuffle=True, random_state=42).split(X_df, y_arr))

        def objective(trial):
            a = trial.suggest_float("alpha", 0.1, 10.0, log=True)
            ls = trial.suggest_float("length_scale", 0.5, 100.0, log=True)
            nr = trial.suggest_int("n_restarts", 3, 8)
            nu = trial.suggest_categorical("nu", [1.5, 2.5])
            ii = trial.suggest_int("irls_iters", 1, 3) if self.robust else None
            hd = trial.suggest_float("huber_delta", 0.5, 3.0, log=True) if self.robust else None

            rmses = []
            for ti, vi in splits:
                m = self._make_model(a, ls, nr, nu, ii, hd)
                try:
                    kw = {}
                    if groups_arr is not None: kw["groups"] = groups_arr[ti]
                    m.fit(X_df.iloc[ti], y_arr[ti], **kw)
                    rmses.append(float(np.sqrt(mean_squared_error(y_arr[vi], m.predict(X_df.iloc[vi])))))
                except Exception:
                    rmses.append(1000.0)
            return float(np.mean(rmses)) + self.variance_penalty * float(np.std(rmses))

        study = optuna.create_study(direction="minimize")
        default = {"alpha": 1.0, "length_scale": 5.0, "n_restarts": 5, "nu": 2.5}
        if self.robust:
            default.update({"irls_iters": self.irls_iters, "huber_delta": self.huber_delta})
        study.enqueue_trial(default)
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        best = study.best_params
        print(f"  TunedMultiTargetGPR best: alpha={best['alpha']:.4f}, "
              f"length_scale={best['length_scale']:.4f}, n_restarts={best['n_restarts']}, nu={best['nu']}"
              + (f", irls_iters={best['irls_iters']}, huber_delta={best['huber_delta']:.4f}" if self.robust else ""))

        self._model = self._make_model(best["alpha"], best["length_scale"], best["n_restarts"],
                                        best["nu"], best.get("irls_iters"), best.get("huber_delta"))
        kw = dict(fit_params)
        if groups is not None: kw["groups"] = groups
        self._model.fit(X, y, **kw)
        self._best_params = best
        return self

    def predict(self, X): return self._model.predict(X)
    def predict_std(self, X):
        return self._model.predict_std(X) if hasattr(self._model, "predict_std") else (self.predict(X), np.zeros(len(X)))


def make_tuned_multitarget_gpr(n_trials=100):
    return TunedMultiTargetGPR(n_trials=n_trials)

def make_tuned_multitarget_gpr_robust(n_trials=100, irls_iters=2, huber_delta=1.0):
    return TunedMultiTargetGPR(n_trials=n_trials, robust=True, irls_iters=irls_iters, huber_delta=huber_delta)

def make_gpr_multi_blend(mt_weight=0.7):
    return AveragingEnsemble(
        estimators=[("gpr_multi", make_multitarget_gpr()), ("gpr", make_physics_gpr())],
        weights=[mt_weight, 1.0 - mt_weight],
    )

def make_gpr_multi_adaptive(adaptation_weight=0.5):
    return AdaptivePhysicsGPR(adaptation_weight=adaptation_weight, n_early_cuts=5,
                              base_estimator=make_multitarget_gpr())

def make_tuned_multitarget_gpr_adaptive(adaptation_weight=0.7, n_trials=100):
    return AdaptivePhysicsGPR(adaptation_weight=adaptation_weight, n_early_cuts=5,
                              base_estimator=make_tuned_multitarget_gpr(n_trials=n_trials))


# ---- LightGBM early stopping ------------------------------------------------

def train_lgbm_with_early_stopping(model, X_train, y_train, X_val, y_val,
                                    early_stopping_rounds=50, verbose_eval=0):
    try:
        from lightgbm import early_stopping, log_evaluation
        callbacks = [early_stopping(early_stopping_rounds), log_evaluation(verbose_eval)]
    except ImportError:
        callbacks = None
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=callbacks)
