"""Clinical feature engineering for the Parkinson true-OFF prediction task.

Three families of features:

1. **Per-visit** (safe — computed row-by-row or with expanding windows
   over the *same patient's earlier visits*):
   disease_duration, visit_rank, lag/expanding features on off/on/ledd,
   pharmacokinetic proxy, missingness indicators, derived quantities.

2. **Patient-level aggregates** — computed via `add_patient_aggregates`,
   which must receive only the *training fold* rows as `agg_source` to
   avoid target leakage.  For unseen patients (test set) the function
   falls back to the global mean of the training fold.

3. **Per-patient linear trend** — computed via `add_patient_trend_features`.
   For each visit, fits a linear regression of *target* vs *disease_duration*
   on all *prior* visits of the same patient (expanding window, no leakage).
   Provides `trend_pred`, `patient_slope`, `patient_intercept` as inputs to
   HGBR.  These are the highest-gain features found in ablation (4.68→3.09).
   For test patients (no target history) they are left as NaN — HGBR routes
   NaN as a separate branch.

4. **Rich temporal features** — computed via `build_rich_features`.
   Quadratic patient OLS trend, expanding min/max/std of target, ON/OFF
   rate-of-change, pharmacokinetic correction factor. Uses fast numpy loops
   instead of pandas `groupby.transform(lambda)` (≈ 85× faster).

Usage
-----
>>> df_sorted = raw.sort_values(['patient_id', 'age'])
>>> df_feat   = build_features(df_sorted)
>>> df_feat   = add_patient_trend_features(df_feat, target_col='target')
>>> # inside each CV fold:
>>> df_tr = add_patient_aggregates(df_tr, df_tr)
>>> df_val = add_patient_aggregates(df_val, df_tr)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


# ── Fast expanding-window helpers (numpy, O(n) per column) ─────────────────

def _expanding_stat_by_group(
    arr: np.ndarray,
    pids: np.ndarray,
    stat: str = "mean",
) -> np.ndarray:
    """Compute per-group expanding statistic, shifted by 1 (uses PRIOR rows only).

    Parameters
    ----------
    arr :
        1-D float array of values (NaN for missing).
    pids :
        1-D array of group keys, in the same order as *arr*.
        **Must be sorted so all rows of the same group are contiguous.**
    stat :
        One of ``'mean'``, ``'min'``, ``'max'``, ``'std'``, ``'sum'``,
        ``'count'``.

    Returns
    -------
    np.ndarray
        Same shape as *arr*; NaN for the first row of each group.
    """
    n = len(arr)
    result = np.full(n, np.nan)

    if stat == "mean":
        cum_s = 0.0; cum_n = 0; prev = None
        for i in range(n):
            if pids[i] != prev:
                cum_s = 0.0; cum_n = 0; prev = pids[i]
            result[i] = cum_s / cum_n if cum_n > 0 else np.nan
            v = arr[i]
            if np.isfinite(v):
                cum_s += v; cum_n += 1

    elif stat == "sum":
        cum_s = 0.0; cum_n = 0; prev = None
        for i in range(n):
            if pids[i] != prev:
                cum_s = 0.0; cum_n = 0; prev = pids[i]
            result[i] = cum_s if cum_n > 0 else np.nan
            v = arr[i]
            if np.isfinite(v):
                cum_s += v; cum_n += 1

    elif stat == "count":
        cum_n = 0; prev = None
        for i in range(n):
            if pids[i] != prev:
                cum_n = 0; prev = pids[i]
            result[i] = float(cum_n)
            if np.isfinite(arr[i]):
                cum_n += 1

    elif stat == "min":
        cur_min = np.inf; cum_n = 0; prev = None
        for i in range(n):
            if pids[i] != prev:
                cur_min = np.inf; cum_n = 0; prev = pids[i]
            result[i] = cur_min if cum_n > 0 else np.nan
            v = arr[i]
            if np.isfinite(v):
                if v < cur_min:
                    cur_min = v
                cum_n += 1

    elif stat == "max":
        cur_max = -np.inf; cum_n = 0; prev = None
        for i in range(n):
            if pids[i] != prev:
                cur_max = -np.inf; cum_n = 0; prev = pids[i]
            result[i] = cur_max if cum_n > 0 else np.nan
            v = arr[i]
            if np.isfinite(v):
                if v > cur_max:
                    cur_max = v
                cum_n += 1

    elif stat == "std":
        # Welford's online algorithm for variance
        cum_n = 0; mean_ = 0.0; M2 = 0.0; prev = None
        prev_n = 0; prev_mean = 0.0; prev_M2 = 0.0
        # We need the PRIOR state, so store last state before updating
        p_n = 0; p_mean = 0.0; p_M2 = 0.0
        prev_pid = None
        for i in range(n):
            if pids[i] != prev_pid:
                cum_n = 0; mean_ = 0.0; M2 = 0.0; prev_pid = pids[i]
            # snapshot before update
            result[i] = np.sqrt(M2 / (cum_n - 1)) if cum_n >= 2 else np.nan
            v = arr[i]
            if np.isfinite(v):
                cum_n += 1
                delta = v - mean_
                mean_ += delta / cum_n
                M2 += delta * (v - mean_)

    return result


def _lag_by_group(arr: np.ndarray, pids: np.ndarray, shift: int = 1) -> np.ndarray:
    """Shift values within groups (NaN at group starts)."""
    n = len(arr)
    result = np.full(n, np.nan)
    buf: list[float] = []
    prev = None
    for i in range(n):
        if pids[i] != prev:
            buf = []; prev = pids[i]
        if len(buf) >= shift:
            result[i] = buf[-shift]
        buf.append(arr[i])
    return result


# ── Public API ──────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with per-visit engineered features appended.

    The input must be **sorted by (patient_id, age)** so that cumcount and
    expanding-window operations are chronologically meaningful.  No patient-
    level statistics that include the current visit are computed here.

    Parameters
    ----------
    df :
        Merged visits DataFrame (X_train merged with y_train, or X_test),
        sorted by patient_id then age.

    Returns
    -------
    pd.DataFrame
        Original columns plus the new engineered columns.
    """
    df = df.copy()
    pids = df["patient_id"].values

    # ── Temporal progression ─────────────────────────────────────────────────
    df["disease_duration"] = df["age"] - df["age_at_diagnosis"]
    df["visit_rank"] = df.groupby("patient_id").cumcount()
    df["n_visits"] = df.groupby("patient_id")["patient_id"].transform("count")

    # ── Lag features: previous visit values ──────────────────────────────────
    df["prev_off"]  = _lag_by_group(df["off"].values.astype(float), pids)
    df["prev_on"]   = _lag_by_group(df["on"].values.astype(float), pids)
    df["prev_ledd"] = _lag_by_group(df["ledd"].values.astype(float), pids)

    # ── Expanding-window patient history (excludes current visit) ─────────────
    off_arr = df["off"].values.astype(float)
    on_arr  = df["on"].values.astype(float)
    df["expanding_mean_off"] = _expanding_stat_by_group(off_arr, pids, "mean")
    df["expanding_mean_on"]  = _expanding_stat_by_group(on_arr,  pids, "mean")
    df["expanding_std_off"]  = _expanding_stat_by_group(off_arr, pids, "std")

    # ── Pharmacokinetic proxy ─────────────────────────────────────────────────
    lam = 0.15
    df["levo_conc_off"] = df["ledd"] * np.exp(-lam * df["time_since_intake_off"])
    df["levo_conc_on"]  = df["ledd"] * np.exp(-lam * df["time_since_intake_on"])

    # ── ON/OFF derived quantities ─────────────────────────────────────────────
    df["drug_effect"]  = df["off"] - df["on"]
    df["ledd_per_year"] = df["ledd"] / (df["disease_duration"] + 0.01)

    # ── Missingness indicators ────────────────────────────────────────────────
    df["off_missing"] = df["off"].isna().astype("int8")
    df["on_missing"]  = df["on"].isna().astype("int8")

    return df


def build_rich_features(
    df: pd.DataFrame,
    target_col: str | None = "target",
) -> pd.DataFrame:
    """Return df enriched with all per-visit features + quadratic patient trend.

    Includes everything from :func:`build_features` plus:
    - Expanding min/max/std of off and on (fast numpy loops)
    - Rate of change (off_change, on_change)
    - Days since last visit
    - ON/OFF ratio, PK back-correction
    - Cohort × gene interaction string
    - Quadratic patient OLS trend (trend_pred_q2, quad_coef)
    - Expanding stats of target (exp_mean/max/min/std_target)

    Parameters
    ----------
    df :
        Sorted by (patient_id, age).
    target_col :
        Name of the target column.  Pass ``None`` for test data.
    """
    df = df.copy()
    pids = df["patient_id"].values

    # ── Basic temporal ────────────────────────────────────────────────────────
    df["disease_duration"] = df["age"] - df["age_at_diagnosis"]
    df["visit_rank"]  = df.groupby("patient_id").cumcount()
    df["n_visits"]    = df.groupby("patient_id")["patient_id"].transform("count")

    # ── Lag features ─────────────────────────────────────────────────────────
    off_arr  = df["off"].values.astype(float)
    on_arr   = df["on"].values.astype(float)
    ledd_arr = df["ledd"].values.astype(float)
    age_arr  = df["age"].values.astype(float)

    df["prev_off"]  = _lag_by_group(off_arr,  pids)
    df["prev_on"]   = _lag_by_group(on_arr,   pids)
    df["prev_ledd"] = _lag_by_group(ledd_arr, pids)

    # ── Days since last visit ─────────────────────────────────────────────────
    df["days_since_last_visit"] = (
        age_arr - _lag_by_group(age_arr, pids)
    ) * 365.25

    # ── Expanding stats on off and on ─────────────────────────────────────────
    for col, arr in [("off", off_arr), ("on", on_arr)]:
        df[f"exp_mean_{col}"] = _expanding_stat_by_group(arr, pids, "mean")
        df[f"exp_std_{col}"]  = _expanding_stat_by_group(arr, pids, "std")
        df[f"exp_min_{col}"]  = _expanding_stat_by_group(arr, pids, "min")
        df[f"exp_max_{col}"]  = _expanding_stat_by_group(arr, pids, "max")

    # ── Rate of change ────────────────────────────────────────────────────────
    df["off_change"] = off_arr - _lag_by_group(off_arr, pids)
    df["on_change"]  = on_arr  - _lag_by_group(on_arr,  pids)

    # ── Pharmacokinetic proxy + back-correction ───────────────────────────────
    lam = 0.15
    df["levo_conc_on"]     = df["ledd"] * np.exp(-lam * df["time_since_intake_on"])
    df["levo_conc_off"]    = df["ledd"] * np.exp(-lam * df["time_since_intake_off"])
    df["off_pk_corrected"] = off_arr * np.exp(
        lam * df["time_since_intake_off"].fillna(0).values
    )

    # ── Drug effect, LEDD rate ────────────────────────────────────────────────
    df["drug_effect"]   = df["off"] - df["on"]
    df["ledd_per_year"] = df["ledd"] / (df["disease_duration"] + 0.01)
    df["off_missing"]   = df["off"].isna().astype("int8")
    df["on_missing"]    = df["on"].isna().astype("int8")
    df["on_off_ratio"]  = df["on"] / (df["off"] + 0.1)
    df["cohort_gene"]   = (
        df["cohort"].astype(str) + "_" + df["gene"].fillna("NA").astype(str)
    )

    # ── Per-patient OLS trend (linear + quadratic) with expanding target stats ─
    n  = len(df)
    dd = df["disease_duration"].fillna(0).values

    trend_lin   = np.full(n, np.nan)
    slope_a     = np.full(n, np.nan)
    intercept_a = np.full(n, np.nan)
    trend_q2    = np.full(n, np.nan)
    quad_c      = np.full(n, np.nan)
    exp_mean_t  = np.full(n, np.nan)
    exp_max_t   = np.full(n, np.nan)
    exp_min_t   = np.full(n, np.nan)
    exp_std_t   = np.full(n, np.nan)

    has_target = target_col is not None and target_col in df.columns

    if has_target:
        targets = df[target_col].values.astype(float)
        pid_indices: dict = defaultdict(list)
        for i, pid in enumerate(pids):
            pid_indices[pid].append(i)

        for pid, idxs in pid_indices.items():
            idxs_s = sorted(idxs, key=lambda i: dd[i])

            # Incremental OLS running sums — O(1) per visit, no slicing / lstsq
            s_n = 0; s_x = 0.0; s_y = 0.0; s_xx = 0.0; s_xy = 0.0
            s_xxx = 0.0; s_xxy = 0.0; s_xxxx = 0.0
            # Expanding target running accumulators
            t_n = 0; t_sum = 0.0; t_sum2 = 0.0
            t_min_v = np.inf; t_max_v = -np.inf

            for i in idxs_s:
                x_cur  = dd[i]
                y_cur  = targets[i]
                vx_ok  = np.isfinite(x_cur)
                vy_ok  = np.isfinite(y_cur)

                # ── Record PRIOR expanding target stats ───────────────────
                if t_n > 0:
                    exp_mean_t[i] = t_sum / t_n
                    exp_max_t[i]  = t_max_v
                    exp_min_t[i]  = t_min_v
                    exp_std_t[i]  = (
                        np.sqrt(max(0.0, t_sum2 / t_n - (t_sum / t_n) ** 2))
                        if t_n > 1 else 0.0
                    )

                # ── Linear OLS (≥ 2 valid prior points) ──────────────────
                if s_n >= 2 and vx_ok:
                    denom = s_n * s_xx - s_x * s_x
                    if abs(denom) > 1e-10:
                        b_lin = (s_n * s_xy - s_x * s_y) / denom
                        a_lin = (s_y - b_lin * s_x) / s_n
                        slope_a[i]     = b_lin
                        intercept_a[i] = a_lin
                        trend_lin[i]   = a_lin + b_lin * x_cur

                # ── Quadratic OLS (≥ 3 valid prior points) ───────────────
                if s_n >= 3 and vx_ok:
                    M = np.array(
                        [[s_n,  s_x,   s_xx  ],
                         [s_x,  s_xx,  s_xxx ],
                         [s_xx, s_xxx, s_xxxx]],
                        dtype=np.float64,
                    )
                    r = np.array([s_y, s_xy, s_xxy], dtype=np.float64)
                    try:
                        c = np.linalg.solve(M, r)
                        quad_c[i]   = c[2]
                        trend_q2[i] = c[0] + c[1] * x_cur + c[2] * x_cur ** 2
                    except np.linalg.LinAlgError:
                        pass

                # ── Update running sums with current observation ──────────
                if vx_ok and vy_ok:
                    x2      = x_cur ** 2
                    s_n    += 1;       s_x    += x_cur;          s_y    += y_cur
                    s_xx   += x2;      s_xy   += x_cur * y_cur
                    s_xxx  += x2 * x_cur
                    s_xxy  += x2 * y_cur
                    s_xxxx += x2 * x2
                if vy_ok:
                    t_n += 1; t_sum += y_cur; t_sum2 += y_cur ** 2
                    if y_cur < t_min_v:
                        t_min_v = y_cur
                    if y_cur > t_max_v:
                        t_max_v = y_cur

    df["trend_pred"]        = trend_lin
    df["patient_slope"]     = slope_a
    df["patient_intercept"] = intercept_a
    df["trend_pred_q2"]     = trend_q2
    df["quad_coef"]         = quad_c
    df["exp_mean_target"]   = exp_mean_t
    df["exp_max_target"]    = exp_max_t
    df["exp_min_target"]    = exp_min_t
    df["exp_std_target"]    = exp_std_t

    return df


def add_patient_aggregates(
    df: pd.DataFrame,
    agg_source: pd.DataFrame,
) -> pd.DataFrame:
    """Append patient-level aggregate features to *df*.

    Parameters
    ----------
    df :
        DataFrame to enrich (any split — train, val, or test).
    agg_source :
        Rows used to compute the aggregates.  Pass the **train fold only**
        to prevent leakage.  Unknown patients (test set) fall back to the
        global mean of *agg_source*.

    Returns
    -------
    pd.DataFrame
        *df* with added columns patient_mean_off, patient_mean_on,
        patient_median_off, patient_median_on, patient_mean_ledd,
        patient_std_off.
    """
    df = df.copy()
    for col in ["off", "on", "ledd"]:
        for func in ["mean", "median"]:
            key = f"patient_{func}_{col}"
            series = agg_source.groupby("patient_id")[col].agg(func)
            df[key] = df["patient_id"].map(series).fillna(series.mean())
    series_std = agg_source.groupby("patient_id")["off"].std()
    df["patient_std_off"] = df["patient_id"].map(series_std).fillna(series_std.mean())
    return df


def add_patient_trend_features(
    df: pd.DataFrame,
    target_col: str = "target",
) -> pd.DataFrame:
    """Append per-patient linear-trend features to *df*.

    For each visit i of a patient, fits OLS(target ~ disease_duration) on the
    i-1 prior visits and records the predicted target, slope, and intercept at
    visit i.  Requires at least 2 prior visits; earlier visits receive NaN
    (HGBR handles NaN natively as a separate routing branch).

    The input must be **sorted by (patient_id, age / disease_duration)** so
    that the "prior visits" window is chronologically correct.

    On test data (no *target_col* column) all three outputs are NaN — the
    model learned to route them from training.

    Parameters
    ----------
    df :
        DataFrame already processed by `build_features`, sorted by patient
        then age.
    target_col :
        Name of the target column.  Set to ``None`` or a missing column name
        for test data (all outputs will be NaN).

    Returns
    -------
    pd.DataFrame
        *df* with added columns ``trend_pred``, ``patient_slope``,
        ``patient_intercept``.
    """
    df = df.copy()

    n = len(df)
    trend_pred            = np.full(n, np.nan)
    patient_slope_arr     = np.full(n, np.nan)
    patient_intercept_arr = np.full(n, np.nan)

    has_target = target_col is not None and target_col in df.columns

    if not has_target:
        df["trend_pred"]        = np.nan
        df["patient_slope"]     = np.nan
        df["patient_intercept"] = np.nan
        return df

    dd      = df["disease_duration"].fillna(0).values
    targets = df[target_col].values
    pids    = df["patient_id"].values

    pid_indices: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(pids):
        pid_indices[pid].append(i)

    for pid, idxs in pid_indices.items():
        idxs_sorted = sorted(idxs, key=lambda i: dd[i])
        for j, i in enumerate(idxs_sorted):
            if j < 2:
                continue
            prior_x = dd[idxs_sorted[:j]]
            prior_y = targets[idxs_sorted[:j]]
            valid   = np.isfinite(prior_x) & np.isfinite(prior_y)
            if valid.sum() < 2:
                continue
            px, py = prior_x[valid], prior_y[valid]
            var_x = np.var(px)
            if var_x < 1e-10:
                continue
            slope     = np.cov(px, py)[0, 1] / var_x
            intercept = py.mean() - slope * px.mean()
            patient_slope_arr[i]     = slope
            patient_intercept_arr[i] = intercept
            trend_pred[i]            = slope * dd[i] + intercept

    df["trend_pred"]        = trend_pred
    df["patient_slope"]     = patient_slope_arr
    df["patient_intercept"] = patient_intercept_arr
    return df


def add_off_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append per-patient off-based trend features to *df*.

    Unlike ``add_patient_trend_features``, this function uses the **observed**
    ``off`` score (biased MDS-UPDRS) instead of ``target`` (unbiased).  Since
    ``off`` is available for all visits including Kaggle test patients, these
    features are safe for deployment and produce an honest CV estimate.

    For each visit i of a patient, fits:
      - Linear OLS(off ~ disease_duration) on the i-1 prior visits
      - Quadratic OLS(off ~ disease_duration + disease_duration^2) on ≥3 priors

    Outputs:
      ``lin_pred_off``   : linear prediction of `off` at visit i
      ``off_slope``      : per-patient slope of off vs disease_duration
      ``off_intercept``  : per-patient intercept
      ``quad_pred_off``  : quadratic prediction of `off` at visit i (NaN if <3)
      ``prev_off_resid`` : off[i-1] - lin_pred_off[i-1] (correction signal)

    All outputs are NaN for visit_rank < 2 (insufficient history); HGBR/LightGBM
    route NaN as a separate branch learned during training.

    Parameters
    ----------
    df :
        DataFrame processed by ``build_features``, sorted by patient then age.

    Returns
    -------
    pd.DataFrame
        *df* with the five new columns appended.
    """
    df = df.copy()
    n = len(df)

    lin_pred   = np.full(n, np.nan)
    slope_arr  = np.full(n, np.nan)
    icept_arr  = np.full(n, np.nan)
    quad_pred  = np.full(n, np.nan)
    off_resid  = np.full(n, np.nan)

    dd   = df["disease_duration"].fillna(0).values
    offs = df["off"].values
    pids = df["patient_id"].values

    pid_indices: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(pids):
        pid_indices[pid].append(i)

    for pid, idxs in pid_indices.items():
        idxs_sorted = sorted(idxs, key=lambda i: dd[i])

        # Cache linear predictions for prev_off_resid computation
        prev_lin: dict[int, float] = {}

        for j, i in enumerate(idxs_sorted):
            if j < 2:
                continue
            prior_x = dd[idxs_sorted[:j]]
            prior_y = offs[idxs_sorted[:j]]
            valid   = np.isfinite(prior_x) & np.isfinite(prior_y)
            if valid.sum() < 2:
                continue
            px, py = prior_x[valid], prior_y[valid]

            # Linear OLS
            var_x = np.var(px)
            if var_x < 1e-10:
                continue
            slope     = np.cov(px, py)[0, 1] / var_x
            intercept = py.mean() - slope * px.mean()
            pred_i    = slope * dd[i] + intercept

            slope_arr[i] = slope
            icept_arr[i] = intercept
            lin_pred[i]  = pred_i
            prev_lin[i]  = pred_i  # store for next visit's resid

            # prev_off_resid: off[i-1] - lin_pred[i-1]
            prev_idx = idxs_sorted[j - 1]
            if prev_idx in prev_lin and np.isfinite(offs[prev_idx]):
                off_resid[i] = offs[prev_idx] - prev_lin[prev_idx]

            # Quadratic OLS (requires ≥3 valid points)
            if valid.sum() >= 3:
                px2 = np.column_stack([px, px**2])
                # Least-squares via normal equations
                A = np.column_stack([np.ones(len(px)), px2])
                try:
                    coeffs, *_ = np.linalg.lstsq(A, py, rcond=None)
                    quad_pred[i] = coeffs[0] + coeffs[1] * dd[i] + coeffs[2] * dd[i] ** 2
                except np.linalg.LinAlgError:
                    pass

    df["lin_pred_off"]   = lin_pred
    df["off_slope"]      = slope_arr
    df["off_intercept"]  = icept_arr
    df["quad_pred_off"]  = quad_pred
    df["prev_off_resid"] = off_resid
    return df


def add_fold_safe_encodings(
    df_val: pd.DataFrame,
    df_train: pd.DataFrame,
    target_col: str = "target",
) -> pd.DataFrame:
    """Add fold-safe patient-level and rater-level target encodings.

    Encodings are computed from *df_train* only and mapped onto *df_val*.
    Unseen patients / raters fall back to the global mean of *df_train*.

    Parameters
    ----------
    df_val :
        DataFrame to enrich.
    df_train :
        Source of truth for aggregate statistics (train fold only).
    target_col :
        Column in *df_train* used as the target.
    """
    df_val = df_val.copy()
    for func, fname in [("mean", "mean"), ("median", "median"), ("std", "std")]:
        agg = df_train.groupby("patient_id")[target_col].agg(func)
        fb  = float(df_train[target_col].agg(func))
        df_val[f"patient_target_{fname}"] = (
            df_val["patient_id"].map(agg).fillna(fb)
        )
    for func, fname in [("mean", "mean"), ("std", "std")]:
        agg = df_train.groupby("rater_id")[target_col].agg(func)
        fb  = float(df_train[target_col].agg(func))
        df_val[f"rater_target_{fname}"] = (
            df_val["rater_id"].map(agg).fillna(fb)
        )
    return df_val
