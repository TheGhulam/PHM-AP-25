"""
data_loader.py — Load controller, sensor (ZIP), and wear label data
for the PHM-AP 2025 Tool Wear Challenge.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


TRAINING_SETS = [f"trainset_{i:02d}" for i in range(1, 7)]
EVAL_SETS = [f"evalset_{i:02d}" for i in range(1, 4)]
N_CUTS = 26

SENSOR_COLS = {
    "time": "Date/Time",
    "accel_x": "Acceleration X (g)",
    "accel_y": "Acceleration Y (g)",
    "accel_z": "Acceleration Z (g)",
    "ae": "AE (V)",
}

CTRL_START_COL = "start_cut"
CTRL_END_COL = "end_cut"


# ---- Wear labels -----------------------------------------------------------

def load_wear_labels(csv_path: str | Path) -> pd.DataFrame:
    """Load and normalise wear measurements CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Wear labels CSV not found: {path}")

    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    set_col = _find_col(df, ["set", "set_no", "set_name", "dataset", "trainset", "evalset"])
    cut_col = _find_col(df, ["cut", "cut_num", "cut_no", "cut_number"])
    wear_col = _find_col(
        df, ["wear", "vb", "flank_wear", "tool_wear", "value", "measurement", "measured_wear"],
    )

    result = pd.DataFrame({
        "set_name": df[set_col].astype(str).str.strip(),
        "cut_num": df[cut_col].astype(int),
        "wear": df[wear_col].astype(float),
    })
    return result.sort_values(["set_name", "cut_num"]).reset_index(drop=True)


def handle_wear_label_nans(
    wear_df: pd.DataFrame,
    policy: str = "missing_supervision",
) -> pd.DataFrame:
    """Apply a missing-label policy to sparse wear measurements."""
    policy_normalized = policy.strip().lower()
    if policy_normalized not in {"missing_supervision", "skip", "interpolate", "keep"}:
        raise ValueError(f"Unknown wear NaN policy '{policy}'.")

    if wear_df.empty or "wear" not in wear_df.columns or not wear_df["wear"].isna().any():
        return wear_df

    if policy_normalized in {"missing_supervision", "skip"}:
        return wear_df.dropna(subset=["wear"]).reset_index(drop=True)

    if policy_normalized == "interpolate":
        out = wear_df.sort_values("cut_num").copy()
        out["wear"] = out["wear"].interpolate(method="linear", limit_area="inside")
        return out.reset_index(drop=True)

    return wear_df


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    for c in candidates:
        matches = [col for col in df.columns if c in col]
        if matches:
            return matches[0]
    raise KeyError(f"Could not find any of {candidates} in columns {list(df.columns)}.")


# ---- Controller data --------------------------------------------------------

def load_controller_cut(set_path: str | Path, cut_num: int) -> pd.DataFrame:
    """Load raw controller CSV for a single cut."""
    set_path = Path(set_path)
    csv_path = set_path / f"Cut_{cut_num:02d}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Controller CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)
    for col in [CTRL_START_COL, CTRL_END_COL, "timestamp", "start_step", "end_step"]:
        if col in df.columns:
            try:
                df[col] = pd.to_datetime(df[col], utc=False)
            except Exception:
                pass
    return df


def get_cut_time_window(controller_df: pd.DataFrame) -> tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """Extract start/end timestamps for a cut from its controller data."""
    start = end = None
    if CTRL_START_COL in controller_df.columns:
        col = controller_df[CTRL_START_COL]
        if pd.api.types.is_datetime64_any_dtype(col):
            start = col.dropna().min()
    if CTRL_END_COL in controller_df.columns:
        col = controller_df[CTRL_END_COL]
        if pd.api.types.is_datetime64_any_dtype(col):
            end = col.dropna().max()
    return start, end


# ---- Sensor data (ZIP files) -----------------------------------------------

def _parse_zip_cut_range(zip_name: str) -> tuple[int, int]:
    match = re.search(r"_(\d+)_(\d+)\.zip$", zip_name, re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse cut range from ZIP name: {zip_name}")
    return int(match.group(1)), int(match.group(2))


def _find_zip_for_cut(sensor_set_path: Path, cut_num: int) -> Path:
    zips = sorted(sensor_set_path.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"No ZIP files found in {sensor_set_path}")
    for zp in zips:
        try:
            lo, hi = _parse_zip_cut_range(zp.name)
            if lo <= cut_num <= hi:
                return zp
        except ValueError:
            continue
    raise FileNotFoundError(f"No ZIP file covers cut {cut_num} in {sensor_set_path}.")


def _load_sensor_csv_from_zip(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError(f"No CSV found inside {zip_path}")
        csv_name = csv_names[0]
        if len(csv_names) > 1:
            for name in csv_names:
                if any(k in name.lower() for k in ("accel", "sensor", "data")):
                    csv_name = name
                    break
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, low_memory=False)
    return df


def _parse_sensor_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    time_col = SENSOR_COLS["time"]
    if time_col not in df.columns:
        for col in df.columns:
            if "time" in col.lower() or "date" in col.lower():
                time_col = col
                break
        else:
            return df
    try:
        df = df.copy()
        df[time_col] = pd.to_datetime(df[time_col])
    except Exception:
        pass
    return df


def load_sensor_cut(
    sensor_set_path: str | Path,
    cut_num: int,
    controller_df: Optional[pd.DataFrame] = None,
    downsample_factor: int = 1,
) -> pd.DataFrame:
    """Load sensor data for a single cut, sliced by controller timestamps."""
    sensor_set_path = Path(sensor_set_path)
    zip_path = _find_zip_for_cut(sensor_set_path, cut_num)
    df = _load_sensor_csv_from_zip(zip_path)
    df = _parse_sensor_timestamps(df)

    start_ts = end_ts = None
    if controller_df is not None:
        start_ts, end_ts = get_cut_time_window(controller_df)

    time_col = SENSOR_COLS["time"]
    sliced = False

    if start_ts is not None and end_ts is not None and time_col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[time_col]):
            ts_series = df[time_col]
            if ts_series.dt.tz is not None:
                ts_series = ts_series.dt.tz_localize(None)
            if start_ts.tzinfo is not None:
                start_ts = start_ts.tz_localize(None)
            if end_ts.tzinfo is not None:
                end_ts = end_ts.tz_localize(None)
            mask = (ts_series >= start_ts) & (ts_series <= end_ts)
            df = df[mask].copy()
            sliced = True

    if not sliced:
        lo, hi = _parse_zip_cut_range(zip_path.name)
        if lo != hi:
            import warnings
            warnings.warn(
                f"Could not align sensor data to cut {cut_num} timestamps. "
                f"Returning all data from {zip_path.name} (cuts {lo}–{hi}).",
                UserWarning, stacklevel=2,
            )

    if downsample_factor > 1:
        df = df.iloc[::downsample_factor].copy()

    df = df.reset_index(drop=True)
    df.index.name = "sample_idx"
    return df


def load_sensor_cuts(
    sensor_set_path: str | Path,
    controller_set_path: str | Path,
    cut_nums: Optional[list[int]] = None,
    downsample_factor: int = 1,
    show_progress: bool = True,
) -> dict[int, pd.DataFrame]:
    """Load sensor data for multiple cuts."""
    if cut_nums is None:
        cut_nums = list(range(1, N_CUTS + 1))

    result: dict[int, pd.DataFrame] = {}
    total_cuts = len(cut_nums)
    for idx, cut_num in enumerate(cut_nums, start=1):
        if show_progress:
            print(f"    [sensor {idx}/{total_cuts}] cut={cut_num:02d}")
        ctrl_path = Path(controller_set_path)
        ctrl_df = None
        ctrl_csv = ctrl_path / f"Cut_{cut_num:02d}.csv"
        if ctrl_csv.exists():
            ctrl_df = load_controller_cut(ctrl_path, cut_num)
        sensor_df = load_sensor_cut(
            sensor_set_path, cut_num, controller_df=ctrl_df,
            downsample_factor=downsample_factor,
        )
        result[cut_num] = sensor_df
    return result


# ---- Physics pseudo-labels --------------------------------------------------

def physics_pseudo_labels(
    cut_records: pd.DataFrame,
    pseudo_weight: float = 0.6,
    n_iterations: int = 1,
) -> pd.DataFrame:
    """Generate pseudo-labels using Taylor's tool wear model (VB = C * t^n)."""
    from scipy.optimize import curve_fit

    def _taylor(t, C, n):
        return C * np.power(np.maximum(t, 1e-6), n)

    result = cut_records.copy()
    result["is_measured"] = result["wear"].notna()
    result["sample_weight"] = 1.0

    for set_name, group_idx in result.groupby("set_name").groups.items():
        group = result.loc[group_idx]
        measured = group[group["is_measured"]].sort_values("cut_num")
        if len(measured) < 2:
            continue

        known_cuts = measured["cut_num"].values.astype(float)
        known_wear = measured["wear"].values.astype(float)
        all_cuts = group["cut_num"].values.astype(float)

        fit_cuts = known_cuts.copy()
        fit_wear = known_wear.copy()

        for _ in range(n_iterations):
            try:
                p0 = [float(known_wear.mean()), 0.5]
                popt, _ = curve_fit(
                    _taylor, fit_cuts, fit_wear,
                    p0=p0, bounds=([0.0, 0.0], [np.inf, 3.0]), maxfev=10000,
                )
                C, n = float(popt[0]), float(popt[1])
            except Exception:
                C, n = float(known_wear[-1]), 0.0

            pseudo_wear = _taylor(all_cuts, C, n)
            fit_cuts = all_cuts
            fit_wear = pseudo_wear.copy()
            for i, cut in enumerate(group.sort_values("cut_num")["cut_num"].values):
                if cut in known_cuts:
                    idx_in_known = np.where(known_cuts == cut)[0]
                    if len(idx_in_known) > 0:
                        fit_wear[i] = known_wear[idx_in_known[0]]

        result.loc[group_idx, "wear"] = pseudo_wear
        interp_idx = group_idx[~group["is_measured"].values]
        if len(interp_idx) > 0:
            result.loc[interp_idx, "sample_weight"] = pseudo_weight

    return result


def gtwm_pseudo_labels(
    cut_records: pd.DataFrame,
    pseudo_weight: float = 0.6,
    zone_boundaries: tuple[int, int] = (3, 20),
) -> pd.DataFrame:
    """Generate pseudo-labels using a three-zone Generic Tool Wear Model.

    Zone 1 (break-in):    exponential approach
    Zone 2 (steady-state): linear
    Zone 3 (accelerated):  exponential rise
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import minimize

    b1, b2 = zone_boundaries
    result = cut_records.copy()
    result["is_measured"] = result["wear"].notna()
    result["sample_weight"] = 1.0

    for set_name, group_idx in result.groupby("set_name").groups.items():
        group = result.loc[group_idx]
        measured = group[group["is_measured"]].sort_values("cut_num")
        if len(measured) < 2:
            continue

        known_cuts = measured["cut_num"].values.astype(float)
        known_wear = measured["wear"].values.astype(float)
        all_cuts = group.sort_values("cut_num")["cut_num"].values.astype(float)

        def _gtwm_curve(t, params):
            a_lin, b_lin, rate_break, rate_accel = params[:4]
            out = np.empty_like(t, dtype=float)
            for i, ti in enumerate(t):
                if ti <= b1:
                    out[i] = a_lin * ti + b_lin + rate_break * np.exp(-0.5 * ti)
                elif ti <= b2:
                    out[i] = a_lin * ti + b_lin
                else:
                    out[i] = a_lin * ti + b_lin + rate_accel * (np.exp(0.15 * (ti - b2)) - 1.0)
            return out

        def _loss(params):
            pred = _gtwm_curve(known_cuts, params)
            return float(np.sum((pred - known_wear) ** 2))

        if len(known_cuts) >= 2:
            coeffs = np.polyfit(known_cuts, known_wear, 1)
            a_init, b_init = float(coeffs[0]), float(coeffs[1])
        else:
            a_init, b_init = 1.0, float(known_wear[0])

        x0 = np.array([a_init, b_init, 5.0, 2.0])
        bounds = [(0.0, None), (None, None), (-50.0, 100.0), (0.0, 200.0)]

        try:
            opt = minimize(_loss, x0, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 2000, "ftol": 1e-12})
            best_params = opt.x
        except Exception:
            best_params = None

        if best_params is not None:
            raw_pseudo = _gtwm_curve(all_cuts, best_params)
        else:
            pchip = PchipInterpolator(known_cuts, known_wear)
            raw_pseudo = pchip(all_cuts)

        # Anchor to measured points via affine transform per segment
        pseudo_wear = raw_pseudo.copy()
        sorted_group = group.sort_values("cut_num")

        for j in range(len(known_cuts) - 1):
            c_start, c_end = known_cuts[j], known_cuts[j + 1]
            w_start, w_end = known_wear[j], known_wear[j + 1]
            seg_mask = (all_cuts >= c_start) & (all_cuts <= c_end)
            if not seg_mask.any():
                continue

            seg_raw = raw_pseudo[seg_mask]
            raw_range = seg_raw[-1] - seg_raw[0]

            if abs(raw_range) > 1e-10:
                scale = (w_end - w_start) / raw_range
                offset = w_start - scale * seg_raw[0]
                pseudo_wear[seg_mask] = scale * seg_raw + offset
            else:
                pseudo_wear[seg_mask] = np.linspace(w_start, w_end, int(seg_mask.sum()))

        # Extrapolate before/after measured range
        first_mask = all_cuts < known_cuts[0]
        if first_mask.any() and best_params is not None:
            raw_at_first = float(_gtwm_curve(np.array([known_cuts[0]]), best_params)[0])
            shift = known_wear[0] - raw_at_first
            pseudo_wear[first_mask] = raw_pseudo[first_mask] + shift
            pseudo_wear[first_mask] = np.minimum(pseudo_wear[first_mask], known_wear[0])

        after_mask = all_cuts > known_cuts[-1]
        if after_mask.any() and best_params is not None:
            raw_at_last = float(_gtwm_curve(np.array([known_cuts[-1]]), best_params)[0])
            shift = known_wear[-1] - raw_at_last
            pseudo_wear[after_mask] = raw_pseudo[after_mask] + shift
            pseudo_wear[after_mask] = np.maximum(pseudo_wear[after_mask], known_wear[-1])

        # Enforce monotonicity
        from sklearn.isotonic import IsotonicRegression
        ir = IsotonicRegression(increasing=True)
        pseudo_wear = ir.fit_transform(all_cuts, pseudo_wear)

        result.loc[sorted_group.index, "wear"] = pseudo_wear
        interp_idx = sorted_group.index[~result.loc[sorted_group.index, "is_measured"].values]
        if len(interp_idx) > 0:
            result.loc[interp_idx, "sample_weight"] = pseudo_weight

    return result


# ---- Full dataset loader ----------------------------------------------------

def load_dataset(
    base_path: str | Path,
    set_name: str,
    wear_labels_df: Optional[pd.DataFrame] = None,
    downsample_factor: int = 1,
    load_sensor: bool = True,
    show_progress: bool = True,
) -> dict:
    """Load all data for one training or evaluation set."""
    base_path = Path(base_path)
    ctrl_root = base_path / "Controller_Data" / set_name
    sensor_root = base_path / "Sensor_Data" / set_name

    if not ctrl_root.exists():
        raise FileNotFoundError(f"Controller data not found at {ctrl_root}.")

    available_cuts = sorted(
        int(p.stem.split("_")[-1]) for p in ctrl_root.glob("Cut_*.csv")
    )
    if not available_cuts:
        raise FileNotFoundError(f"No Cut_XX.csv files found in {ctrl_root}")

    controller: dict[int, pd.DataFrame] = {}
    total_cuts = len(available_cuts)
    for idx, cut_num in enumerate(available_cuts, start=1):
        if show_progress:
            print(f"  [controller {idx}/{total_cuts}] cut={cut_num:02d}")
        controller[cut_num] = load_controller_cut(ctrl_root, cut_num)

    sensor: dict[int, pd.DataFrame] = {}
    if load_sensor and sensor_root.exists():
        sensor = load_sensor_cuts(
            sensor_root, ctrl_root, cut_nums=available_cuts,
            downsample_factor=downsample_factor, show_progress=show_progress,
        )

    wear = pd.DataFrame(columns=["cut_num", "wear"])
    if wear_labels_df is not None:
        mask = wear_labels_df["set_name"].str.strip() == set_name.strip()
        subset = wear_labels_df[mask][["cut_num", "wear"]].copy()
        wear = subset.sort_values("cut_num").reset_index(drop=True)

    return {
        "set_name": set_name,
        "controller": controller,
        "sensor": sensor,
        "wear": wear,
        "available_cuts": available_cuts,
    }


def load_all_training(
    training_base: str | Path,
    downsample_factor: int = 1,
    load_sensor: bool = True,
    show_progress: bool = True,
) -> list[dict]:
    """Load all 6 training datasets."""
    training_base = Path(training_base)
    wear_csv = training_base / "trainset_toolwear_measurement.csv"
    wear_labels = load_wear_labels(wear_csv) if wear_csv.exists() else None

    datasets = []
    for idx, set_name in enumerate(TRAINING_SETS, start=1):
        ctrl_root = training_base / "Controller_Data" / set_name
        if not ctrl_root.exists():
            print(f"[WARN] {set_name} not found, skipping.")
            continue
        print(f"Loading {set_name} ({idx}/{len(TRAINING_SETS)})...")
        ds = load_dataset(
            training_base, set_name, wear_labels_df=wear_labels,
            downsample_factor=downsample_factor, load_sensor=load_sensor,
            show_progress=show_progress,
        )
        datasets.append(ds)
        print(f"  cuts={ds['available_cuts']}, wear rows={len(ds['wear'])}")
    return datasets


def load_all_eval(
    eval_base: str | Path,
    downsample_factor: int = 1,
    load_sensor: bool = True,
    wear_nan_policy: str = "missing_supervision",
    show_progress: bool = True,
) -> list[dict]:
    """Load all 3 evaluation datasets."""
    eval_base = Path(eval_base)
    wear_csv = eval_base / "evalset_toolwear_measurement.csv"
    wear_labels = load_wear_labels(wear_csv) if wear_csv.exists() else None

    datasets = []
    for idx, set_name in enumerate(EVAL_SETS, start=1):
        ctrl_root = eval_base / "Controller_Data" / set_name
        if not ctrl_root.exists():
            print(f"[WARN] {set_name} not found, skipping.")
            continue
        print(f"Loading {set_name} ({idx}/{len(EVAL_SETS)})...")
        ds = load_dataset(
            eval_base, set_name, wear_labels_df=wear_labels,
            downsample_factor=downsample_factor, load_sensor=load_sensor,
            show_progress=show_progress,
        )
        ds["wear"] = handle_wear_label_nans(ds["wear"], policy=wear_nan_policy)
        datasets.append(ds)
        print(f"  cuts={ds['available_cuts']}, known wear rows={len(ds['wear'])}")
    return datasets


# ---- Convenience: flatten to per-cut records --------------------------------

def datasets_to_cut_records(
    datasets: list[dict],
    include_sensor: bool = False,
) -> pd.DataFrame:
    """Flatten dataset dicts into one DataFrame with one row per cut."""
    rows = []
    for ds in datasets:
        set_name = ds["set_name"]
        wear_map: dict[int, float] = {}
        if not ds["wear"].empty:
            wear_map = dict(zip(ds["wear"]["cut_num"], ds["wear"]["wear"]))
        for cut_num in ds["available_cuts"]:
            row = {
                "set_name": set_name,
                "cut_num": cut_num,
                "wear": wear_map.get(cut_num, np.nan),
                "controller_df": ds["controller"].get(cut_num),
            }
            if include_sensor:
                row["sensor_df"] = ds["sensor"].get(cut_num)
            rows.append(row)
    return pd.DataFrame(rows)


# ---- PCHIP interpolation ---------------------------------------------------

def interpolate_wear_labels(
    cut_records: pd.DataFrame,
    distance_weights: bool = True,
    base_interp_weight: float = 0.5,
) -> pd.DataFrame:
    """PCHIP-interpolate wear labels for unmeasured cuts."""
    from scipy.interpolate import PchipInterpolator

    result = cut_records.copy()
    result["is_measured"] = result["wear"].notna()
    result["sample_weight"] = 1.0

    for set_name, group_idx in result.groupby("set_name").groups.items():
        group = result.loc[group_idx]
        measured = group[group["is_measured"]].sort_values("cut_num")
        if len(measured) < 2:
            continue

        known_cuts = measured["cut_num"].values.astype(float)
        known_wear = measured["wear"].values.astype(float)

        interp_fn = PchipInterpolator(known_cuts, known_wear)
        all_cuts = group["cut_num"].values.astype(float)
        result.loc[group_idx, "wear"] = interp_fn(all_cuts)

        interp_idx = group_idx[~group["is_measured"].values]
        if len(interp_idx) == 0:
            continue

        if distance_weights:
            intervals = np.diff(known_cuts)
            half_interval = float(intervals.min() / 2.0) if len(intervals) > 0 else 2.5
            for idx in interp_idx:
                cut = float(result.loc[idx, "cut_num"])
                dist = float(np.min(np.abs(known_cuts - cut)))
                w = 1.0 - 0.5 * (dist / half_interval)
                result.loc[idx, "sample_weight"] = float(np.clip(w, 0.3, 0.9))
        else:
            result.loc[interp_idx, "sample_weight"] = base_interp_weight

    return result
