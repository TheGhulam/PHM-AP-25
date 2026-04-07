"""
features.py — Feature extraction pipeline for the PHM-AP 2025 Tool Wear Challenge.

Feature groups:
  A. Controller features   — aggregated statistics per cut
  B. Manual sensor features — RMS, kurtosis, spectral bands, etc.
  B2. catch22/catch24      — 22 canonical time-series features
  B3. Wavelet DWT          — energy, entropy, kurtosis per sub-band
  C. tsfresh               — automated feature extraction (optional)
  D. Meta features         — cut number, initial wear, physics-inspired terms
  E. Window aggregation    — rolling statistics (GSI-MACS insight)
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


# ---- A. Controller features -------------------------------------------------

CTRL_NUMERIC_COLS = [
    "feedrate", "mainSpndLoad", "mainSpndSpd",
    "X_load", "Y_load", "Z_load", "A_load", "B_load",
]
CTRL_AGG_FUNCS = ["mean", "std", "max", "min"]


def extract_controller_features(ctrl_df: Optional[pd.DataFrame]) -> dict:
    feats: dict = {}
    if ctrl_df is None or ctrl_df.empty:
        for col in CTRL_NUMERIC_COLS:
            for fn in CTRL_AGG_FUNCS:
                feats[f"ctrl_{col}_{fn}"] = np.nan
        feats["ctrl_cut_duration_s"] = np.nan
        feats["ctrl_n_steps"] = np.nan
        return feats

    for col in CTRL_NUMERIC_COLS:
        if col in ctrl_df.columns:
            series = pd.to_numeric(ctrl_df[col], errors="coerce").dropna()
            for fn in CTRL_AGG_FUNCS:
                feats[f"ctrl_{col}_{fn}"] = getattr(series, fn)() if len(series) > 0 else np.nan
        else:
            for fn in CTRL_AGG_FUNCS:
                feats[f"ctrl_{col}_{fn}"] = np.nan

    if "start_cut" in ctrl_df.columns and "end_cut" in ctrl_df.columns:
        try:
            starts = pd.to_datetime(ctrl_df["start_cut"], errors="coerce")
            ends = pd.to_datetime(ctrl_df["end_cut"], errors="coerce")
            duration = (ends.max() - starts.min()).total_seconds()
            feats["ctrl_cut_duration_s"] = duration if duration > 0 else np.nan
        except Exception:
            feats["ctrl_cut_duration_s"] = np.nan
    else:
        feats["ctrl_cut_duration_s"] = np.nan

    feats["ctrl_n_steps"] = ctrl_df["step_no"].nunique() if "step_no" in ctrl_df.columns else np.nan
    return feats


# ---- B. Manual sensor features ----------------------------------------------

SENSOR_SIGNAL_COLS = {
    "accel_x": "Acceleration X (g)",
    "accel_y": "Acceleration Y (g)",
    "accel_z": "Acceleration Z (g)",
    "ae": "AE (V)",
}

_SENSOR_STATS = [
    "rms", "mean", "std", "kurtosis", "skew", "crest", "shape",
    "spec_centroid", "band_0_1k", "band_1k_5k", "band_5k_10k", "band_10k_plus",
    "peak", "p5", "p25", "p75", "p95", "iqr",
]


def _rms(x): return float(np.sqrt(np.mean(x ** 2)))

def _crest_factor(x):
    r = _rms(x)
    return float(np.max(np.abs(x)) / r) if r > 0 else np.nan

def _shape_factor(x):
    r = _rms(x)
    m = float(np.mean(np.abs(x)))
    return float(r / m) if m > 0 else np.nan

def _spectral_centroid(x, fs=25600.0):
    if len(x) < 4: return np.nan
    mag = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    total = mag.sum()
    return float((freqs * mag).sum() / total) if total > 0 else np.nan

def _band_energy_ratio(x, low_hz, high_hz, fs=25600.0):
    if len(x) < 4: return np.nan
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    total = power.sum()
    if total == 0: return np.nan
    return float(power[(freqs >= low_hz) & (freqs < high_hz)].sum() / total)


def extract_manual_sensor_features(
    sensor_df: Optional[pd.DataFrame], fs: float = 25600.0, max_samples: int = 200_000,
) -> dict:
    feats: dict = {}
    if sensor_df is None or sensor_df.empty:
        for key in SENSOR_SIGNAL_COLS:
            for stat in _SENSOR_STATS:
                feats[f"sensor_{key}_{stat}"] = np.nan
        return feats

    for key, col_name in SENSOR_SIGNAL_COLS.items():
        actual_col = _find_sensor_col(sensor_df, col_name, key)
        if actual_col is None:
            for stat in _SENSOR_STATS:
                feats[f"sensor_{key}_{stat}"] = np.nan
            continue

        x = pd.to_numeric(sensor_df[actual_col], errors="coerce").dropna().values
        if len(x) == 0:
            for stat in _SENSOR_STATS:
                feats[f"sensor_{key}_{stat}"] = np.nan
            continue

        x = x[:max_samples]
        feats[f"sensor_{key}_rms"] = _rms(x)
        feats[f"sensor_{key}_mean"] = float(np.mean(x))
        feats[f"sensor_{key}_std"] = float(np.std(x))
        feats[f"sensor_{key}_kurtosis"] = float(scipy_stats.kurtosis(x))
        feats[f"sensor_{key}_skew"] = float(scipy_stats.skew(x))
        feats[f"sensor_{key}_crest"] = _crest_factor(x)
        feats[f"sensor_{key}_shape"] = _shape_factor(x)
        feats[f"sensor_{key}_peak"] = float(np.max(np.abs(x)))
        feats[f"sensor_{key}_spec_centroid"] = _spectral_centroid(x, fs)
        feats[f"sensor_{key}_band_0_1k"] = _band_energy_ratio(x, 0, 1000, fs)
        feats[f"sensor_{key}_band_1k_5k"] = _band_energy_ratio(x, 1000, 5000, fs)
        feats[f"sensor_{key}_band_5k_10k"] = _band_energy_ratio(x, 5000, 10000, fs)
        feats[f"sensor_{key}_band_10k_plus"] = _band_energy_ratio(x, 10000, fs / 2, fs)
        feats[f"sensor_{key}_p5"] = float(np.percentile(x, 5))
        feats[f"sensor_{key}_p25"] = float(np.percentile(x, 25))
        feats[f"sensor_{key}_p75"] = float(np.percentile(x, 75))
        feats[f"sensor_{key}_p95"] = float(np.percentile(x, 95))
        feats[f"sensor_{key}_iqr"] = float(np.percentile(x, 75) - np.percentile(x, 25))
    return feats


def _find_sensor_col(df: pd.DataFrame, *col_names: str) -> Optional[str]:
    for col_name in col_names:
        if col_name in df.columns:
            return col_name
    for col_name in col_names:
        for c in df.columns:
            if col_name.lower() in c.lower():
                return c
    return None


# ---- B2. catch22 features ---------------------------------------------------

def extract_catch22_features(sensor_df: Optional[pd.DataFrame], max_samples: int = 50_000) -> dict:
    try:
        import pycatch22
    except ImportError:
        return {}

    feats: dict = {}
    if sensor_df is None or sensor_df.empty:
        return feats

    for key, col_name in SENSOR_SIGNAL_COLS.items():
        actual_col = _find_sensor_col(sensor_df, col_name, key)
        if actual_col is None:
            continue
        x = pd.to_numeric(sensor_df[actual_col], errors="coerce").dropna().values
        if len(x) == 0:
            continue
        x = x[:max_samples]
        result = pycatch22.catch22_all(x)
        for name, value in zip(result["names"], result["values"]):
            feats[f"c22_{key}_{name}"] = float(value) if np.isfinite(value) else np.nan
        feats[f"c22_{key}_mean"] = float(np.mean(x))
        feats[f"c22_{key}_std"] = float(np.std(x))
    return feats


# ---- B3. Wavelet features ---------------------------------------------------

def extract_wavelet_features(
    sensor_df: Optional[pd.DataFrame],
    max_samples: int = 50_000, wavelet: str = "db5", level: int = 5,
) -> dict:
    try:
        import pywt
    except ImportError:
        return {}

    feats: dict = {}
    if sensor_df is None or sensor_df.empty:
        return feats

    for key, col_name in SENSOR_SIGNAL_COLS.items():
        actual_col = _find_sensor_col(sensor_df, col_name, key)
        if actual_col is None:
            continue
        x = pd.to_numeric(sensor_df[actual_col], errors="coerce").dropna().values
        if len(x) == 0:
            continue

        try:
            coeffs = pywt.wavedec(x[:max_samples], wavelet, level=level)
        except Exception:
            continue

        energies = []
        for j, c in enumerate(coeffs):
            energy = float(np.sum(c ** 2))
            feats[f"wvt_{key}_level{j}_energy"] = energy
            energies.append(energy)
            feats[f"wvt_{key}_level{j}_kurtosis"] = float(scipy_stats.kurtosis(c)) if len(c) >= 4 else 0.0

        total_energy = sum(energies) + 1e-10
        norm_e = [e / total_energy for e in energies]
        feats[f"wvt_{key}_entropy"] = float(-sum(p * np.log(p + 1e-10) for p in norm_e if p > 0))
    return feats


# ---- C. tsfresh features (optional) ----------------------------------------

def extract_tsfresh_features(
    sensor_df: Optional[pd.DataFrame], cut_id: int,
    fc_parameters=None, downsample_for_tsfresh: int = 1,
) -> pd.DataFrame:
    try:
        from tsfresh import extract_features as tsfresh_extract
        from tsfresh.feature_extraction import EfficientFCParameters
    except ImportError:
        return pd.DataFrame()

    if fc_parameters is None:
        fc_parameters = EfficientFCParameters()
    if sensor_df is None or sensor_df.empty:
        return pd.DataFrame()

    rows = sensor_df.copy()
    if downsample_for_tsfresh > 1:
        rows = rows.iloc[::downsample_for_tsfresh]
    rows = rows.reset_index(drop=True)

    col_map = {}
    for key, col_name in SENSOR_SIGNAL_COLS.items():
        actual = _find_sensor_col(rows, col_name, key)
        if actual:
            col_map[actual] = key

    tsfresh_df = rows.rename(columns=col_map)
    keep_cols = [k for k in SENSOR_SIGNAL_COLS.keys() if k in tsfresh_df.columns]
    if not keep_cols:
        return pd.DataFrame()

    tsfresh_df = tsfresh_df[keep_cols].copy()
    tsfresh_df["id"] = cut_id
    tsfresh_df["time"] = np.arange(len(tsfresh_df))
    tsfresh_df = tsfresh_df.dropna(subset=["id", "time"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        features = tsfresh_extract(
            tsfresh_df, column_id="id", column_sort="time",
            default_fc_parameters=fc_parameters, n_jobs=0,
            disable_progressbar=True, impute_function=None,
        )
    return features


# ---- D. Meta features -------------------------------------------------------

def extract_meta_features(cut_num: int, initial_wear: float, first_cut_num: int = 1, set_name: str = "") -> dict:
    denom = float(first_cut_num) if first_cut_num > 0 else 1.0
    linear_estimate = initial_wear * (float(cut_num) / denom)

    return {
        "meta_cut_num": float(cut_num),
        "meta_cut_num_sq": float(cut_num ** 2),
        "meta_cut_num_sqrt": float(np.sqrt(cut_num)),
        "meta_initial_wear": initial_wear,
        "meta_linear_wear_estimate": linear_estimate,
        "meta_cut_x_initial": float(cut_num) * initial_wear,
        "meta_wear_phase": 0 if cut_num <= 3 else (1 if cut_num <= 20 else 2),
        "meta_is_initial_phase": float(cut_num <= 3),
        "meta_is_steady_phase": float(4 <= cut_num <= 20),
        "meta_is_accelerated_phase": float(cut_num > 20),
    }


# ---- D2. Per-trajectory z-score normalization --------------------------------

def normalize_trajectory_features(X_all: pd.DataFrame, set_names: pd.Series) -> pd.DataFrame:
    X_norm = X_all.copy()
    norm_cols = [
        c for c in X_norm.columns
        if (c.startswith("ctrl_") or c.startswith("sensor_"))
        and pd.api.types.is_numeric_dtype(X_norm[c])
    ]
    X_norm[norm_cols] = X_norm[norm_cols].astype(float)
    set_names_arr = set_names.values if hasattr(set_names, "values") else set_names
    for traj in np.unique(set_names_arr):
        mask = set_names_arr == traj
        for col in norm_cols:
            vals = X_norm.loc[mask, col]
            std, mean = float(vals.std()), float(vals.mean())
            if std > 0 and np.isfinite(mean) and np.isfinite(std):
                X_norm.loc[mask, col] = ((vals - mean) / std).astype(float)
    return X_norm


# ---- E. Window aggregation features -----------------------------------------

def add_window_features(feature_df: pd.DataFrame, window: int = 5, agg_cols: Optional[list] = None) -> pd.DataFrame:
    df = feature_df.copy()
    if agg_cols is None:
        agg_cols = [
            c for c in df.columns
            if (c.startswith("sensor_") or c.startswith("ctrl_"))
            and pd.api.types.is_numeric_dtype(df[c])
        ]

    result_frames = []
    for _, group in df.groupby("set_name"):
        group = group.sort_values("cut_num").copy()
        cut_nums = group["cut_num"].values
        win_feats = {}

        for col in agg_cols:
            vals = group[col].values.astype(float)
            means, stds, slopes = [], [], []
            for i in range(len(cut_nums)):
                start = max(0, i - window + 1)
                w = vals[start:i+1]
                means.append(float(np.nanmean(w)) if len(w) > 0 else np.nan)
                stds.append(float(np.nanstd(w)) if len(w) > 1 else 0.0)
                if len(w) >= 2 and not np.all(np.isnan(w)):
                    x = np.arange(len(w), dtype=float)
                    valid = ~np.isnan(w)
                    slopes.append(float(np.polyfit(x[valid], w[valid], 1)[0]) if valid.sum() >= 2 else np.nan)
                else:
                    slopes.append(np.nan)

            win_feats[f"win_{col}_mean"] = means
            win_feats[f"win_{col}_std"] = stds
            win_feats[f"win_{col}_slope"] = slopes
            win_feats[f"delta_{col}"] = np.diff(vals, prepend=vals[0]).tolist()

        result_frames.append(pd.DataFrame(win_feats, index=group.index))

    if result_frames:
        df = df.join(pd.concat(result_frames), how="left")
    return df


# ---- Taylor equation features -----------------------------------------------

def add_taylor_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    df = feature_df.copy()
    dur_col, feed_col, spd_col = "ctrl_cut_duration_s", "ctrl_feedrate_mean", "ctrl_mainSpndSpd_mean"

    result_frames = []
    for _, group in df.groupby("set_name"):
        group = group.sort_values("cut_num").copy()
        dur = pd.to_numeric(group.get(dur_col, 0.0), errors="coerce").fillna(0.0).values
        feed = pd.to_numeric(group.get(feed_col, 0.0), errors="coerce").fillna(0.0).clip(lower=0).values
        spd = pd.to_numeric(group.get(spd_col, 0.0), errors="coerce").fillna(0.0).clip(lower=0).values

        mrr = feed * spd * dur
        taylor_rate = (feed ** 0.3) * (spd ** 0.5) * dur

        result_frames.append(pd.DataFrame({
            "meta_cumul_duration_s": np.cumsum(dur),
            "meta_mrr_proxy": mrr,
            "meta_cumul_mrr": np.cumsum(mrr),
            "meta_taylor_wear_rate": taylor_rate,
            "meta_cumul_taylor_wear": np.cumsum(taylor_rate),
        }, index=group.index))

    if result_frames:
        df = df.join(pd.concat(result_frames), how="left")
    return df


# ---- Top-level: build full feature matrix -----------------------------------

def build_feature_matrix(
    cut_records: pd.DataFrame,
    use_tsfresh: bool = True, use_catch22: bool = True, use_wavelet: bool = True,
    tsfresh_fc_parameters=None, tsfresh_downsample: int = 5,
    sensor_fs: float = 25600.0, wavelet: str = "db5", wavelet_level: int = 5,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    all_rows: list[dict] = []
    tsfresh_frames: list[pd.DataFrame] = []

    # Pre-compute trajectory-level stats
    traj_meta: dict[str, dict] = {}
    for set_name, group in cut_records.groupby("set_name"):
        ctrl_dfs = [r["controller_df"] for _, r in group.iterrows()
                    if r.get("controller_df") is not None and r["controller_df"] is not None]
        if ctrl_dfs:
            all_ctrl = pd.concat(ctrl_dfs, ignore_index=True)
            traj_meta[set_name] = {
                "meta_traj_mean_feedrate": float(pd.to_numeric(all_ctrl.get("feedrate"), errors="coerce").mean()) if "feedrate" in all_ctrl else np.nan,
                "meta_traj_mean_spnd_load": float(pd.to_numeric(all_ctrl.get("mainSpndLoad"), errors="coerce").mean()) if "mainSpndLoad" in all_ctrl else np.nan,
                "meta_traj_mean_spnd_spd": float(pd.to_numeric(all_ctrl.get("mainSpndSpd"), errors="coerce").mean()) if "mainSpndSpd" in all_ctrl else np.nan,
            }
        else:
            traj_meta[set_name] = {"meta_traj_mean_feedrate": np.nan, "meta_traj_mean_spnd_load": np.nan, "meta_traj_mean_spnd_spd": np.nan}

    n_total = len(cut_records)
    for i, (_, row) in enumerate(cut_records.iterrows()):
        set_name = row["set_name"]
        cut_num = int(row["cut_num"])
        ctrl_df = row.get("controller_df")
        sensor_df = row.get("sensor_df")

        if verbose:
            print(f"  Extracting features [{i+1}/{n_total}]: {set_name} cut {cut_num:02d}", end="\r")

        traj_rows = cut_records[cut_records["set_name"] == set_name]
        first_cut = traj_rows["cut_num"].min()
        initial_wear_row = traj_rows[traj_rows["cut_num"] == first_cut]
        initial_wear = (
            float(initial_wear_row["wear"].iloc[0])
            if not initial_wear_row.empty and not pd.isna(initial_wear_row["wear"].iloc[0])
            else 0.0
        )

        feat_dict: dict = {"set_name": set_name, "cut_num": cut_num, "wear": row.get("wear", np.nan)}
        feat_dict.update(extract_controller_features(ctrl_df))
        feat_dict.update(extract_manual_sensor_features(sensor_df, fs=sensor_fs))

        if use_catch22 and sensor_df is not None:
            feat_dict.update(extract_catch22_features(sensor_df))
        if use_wavelet and sensor_df is not None:
            feat_dict.update(extract_wavelet_features(sensor_df, wavelet=wavelet, level=wavelet_level))

        feat_dict.update(extract_meta_features(cut_num, initial_wear, first_cut_num=int(first_cut)))
        feat_dict.update(traj_meta.get(set_name, {"meta_traj_mean_feedrate": np.nan, "meta_traj_mean_spnd_load": np.nan, "meta_traj_mean_spnd_spd": np.nan}))
        all_rows.append(feat_dict)

        if use_tsfresh and sensor_df is not None:
            cut_id = f"{set_name}_{cut_num:02d}"
            tf_feats = extract_tsfresh_features(sensor_df, cut_id=cut_id, fc_parameters=tsfresh_fc_parameters, downsample_for_tsfresh=tsfresh_downsample)
            if not tf_feats.empty:
                tf_feats.index = [cut_id]
                tsfresh_frames.append(tf_feats)

    if verbose:
        print()

    base_df = pd.DataFrame(all_rows)
    base_df["_cut_key"] = base_df["set_name"] + "_" + base_df["cut_num"].apply(lambda x: f"{x:02d}")
    base_df = base_df.set_index("_cut_key")

    if tsfresh_frames:
        tsfresh_all = pd.concat(tsfresh_frames)
        tsfresh_all.columns = ["tsfresh__" + c for c in tsfresh_all.columns]
        base_df = base_df.join(tsfresh_all, how="left")

    meta_cols = ["set_name", "cut_num", "wear"]
    feature_cols = [c for c in base_df.columns if c not in meta_cols]
    X = base_df[feature_cols].copy()

    if verbose:
        print(f"Feature matrix shape: {X.shape}")
        print(f"NaN percentage: {X.isna().mean().mean() * 100:.1f}%")

    return X, list(X.columns)


# ---- Feature selection -------------------------------------------------------

def drop_correlated_features(X: pd.DataFrame, threshold: float = 0.95, verbose: bool = True) -> pd.DataFrame:
    numeric_X = X.select_dtypes(include=[np.number])
    corr = numeric_X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    if verbose and to_drop:
        print(f"Dropping {len(to_drop)} correlated features (threshold={threshold})")
    return X.drop(columns=to_drop, errors="ignore")


def select_features_mutual_info(
    X: pd.DataFrame, y: np.ndarray, k: int = 20, random_state: int = 42, verbose: bool = True,
) -> pd.DataFrame:
    from sklearn.feature_selection import mutual_info_regression
    X_numeric = X.select_dtypes(include=[np.number])
    non_constant = X_numeric.columns[X_numeric.std() > 0]
    X_numeric = X_numeric[non_constant]

    mi = mutual_info_regression(X_numeric.fillna(0), y, random_state=random_state)
    mi_series = pd.Series(mi, index=X_numeric.columns).sort_values(ascending=False)
    top_k = min(k, len(mi_series))
    selected = mi_series.head(top_k).index.tolist()

    if verbose:
        print(f"MI selection: keeping top {top_k}/{len(mi_series)} features")
    return X[selected]


def select_features_ard(
    X: pd.DataFrame, y: np.ndarray, threshold: float = 1e-3,
    min_features: int = 15,
    forced_features: tuple = ("meta_cut_num", "meta_initial_wear", "meta_cut_num_sq"),
    verbose: bool = True,
) -> list:
    import inspect
    from sklearn.linear_model import ARDRegression
    from sklearn.preprocessing import StandardScaler

    X_numeric = X.select_dtypes(include=[np.number])
    non_constant = X_numeric.columns[X_numeric.std() > 0]
    X_numeric = X_numeric[non_constant]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_numeric.fillna(0))

    ard_kwargs = {"threshold_lambda": 1e4, "verbose": False}
    sig = inspect.signature(ARDRegression.__init__)
    if "max_iter" in sig.parameters:
        ard_kwargs["max_iter"] = 500
    else:
        ard_kwargs["n_iter"] = 500

    ard = ARDRegression(**ard_kwargs)
    ard.fit(X_scaled, y)

    relevance = 1.0 / ard.lambda_
    selected = [col for col, rel in zip(X_numeric.columns, relevance) if rel > threshold]

    forced_present = [f for f in forced_features if f in X.columns]
    seen = set()
    ordered = []
    for col in forced_present + selected:
        if col not in seen:
            seen.add(col)
            ordered.append(col)
    selected = ordered

    if len(selected) < min_features:
        rel_series = pd.Series(relevance, index=X_numeric.columns).sort_values(ascending=False)
        for col in rel_series.index:
            if col not in seen:
                selected.append(col)
                seen.add(col)
            if len(selected) >= min_features:
                break

    if verbose:
        print(f"ARD selection: {len(selected)}/{len(X_numeric.columns)} features retained")
    return [col for col in selected if col in X.columns]


def impute_features(X: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            continue
        if X[col].isna().all():
            X[col] = 0.0
        elif X[col].isna().any():
            if strategy == "median":
                X[col] = X[col].fillna(X[col].median())
            elif strategy == "mean":
                X[col] = X[col].fillna(X[col].mean())
            else:
                X[col] = X[col].fillna(0.0)
    return X


# ---- Wear monotonicity inspection -------------------------------------------

def inspect_wear_monotonicity(
    wear_df: pd.DataFrame, set_col: str = "set_name",
    cut_col: str = "cut_num", wear_col: str = "wear", verbose: bool = True,
) -> pd.DataFrame:
    violations = []
    for set_name, group in wear_df.groupby(set_col):
        sg = group.sort_values(cut_col)
        w, c = sg[wear_col].values, sg[cut_col].values
        for i in range(1, len(w)):
            if w[i] < w[i-1]:
                violations.append({"set_name": set_name, "cut_num": int(c[i]),
                                   "wear": float(w[i]), "prev_wear": float(w[i-1]),
                                   "delta": float(w[i] - w[i-1])})
    result = pd.DataFrame(violations)
    if verbose:
        if result.empty:
            print("All wear labels are monotonically non-decreasing.")
        else:
            print(f"Found {len(result)} monotonicity violations.")
    return result
