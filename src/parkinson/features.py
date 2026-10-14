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

    # ── Temporal progression ────────────────────────────────────────────────
    df["disease_duration"] = df["age"] - df["age_at_diagnosis"]
    df["visit_rank"] = df.groupby("patient_id").cumcount()
    df["n_visits"] = df.groupby("patient_id")["patient_id"].transform("count")

    # ── Lag features: previous visit values ─────────────────────────────────
    df["prev_off"] = df.groupby("patient_id")["off"].shift(1)
    df["prev_on"] = df.groupby("patient_id")["on"].shift(1)
    df["prev_ledd"] = df.groupby("patient_id")["ledd"].shift(1)

    # ── Expanding-window patient history (excludes current visit) ───────────
    # These are the highest-signal features: each visit knows the running
    # mean/std of the patient's observed scores up to (but not including) now.
    df["expanding_mean_off"] = df.groupby("patient_id")["off"].transform(
        lambda x: x.expanding().mean().shift(1)
    )
    df["expanding_mean_on"] = df.groupby("patient_id")["on"].transform(
        lambda x: x.expanding().mean().shift(1)
    )
    df["expanding_std_off"] = df.groupby("patient_id")["off"].transform(
        lambda x: x.expanding().std().shift(1)
    )

    # ── Pharmacokinetic proxy ───────────────────────────────────────────────
    # Levodopa blood concentration ≈ LEDD × exp(−λ·t), λ ≈ 0.15 h⁻¹.
    # NaN preserved when time_since_intake_* is missing — HGBR routes it.
    lam = 0.15
    df["levo_conc_off"] = df["ledd"] * np.exp(-lam * df["time_since_intake_off"])
    df["levo_conc_on"] = df["ledd"] * np.exp(-lam * df["time_since_intake_on"])

    # ── ON/OFF derived quantities ───────────────────────────────────────────
    df["drug_effect"] = df["off"] - df["on"]
    df["ledd_per_year"] = df["ledd"] / (df["disease_duration"] + 0.01)

    # ── Missingness indicators ──────────────────────────────────────────────
    df["off_missing"] = df["off"].isna().astype("int8")
    df["on_missing"] = df["on"].isna().astype("int8")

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
    trend_pred        = np.full(n, np.nan)
    patient_slope_arr = np.full(n, np.nan)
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

    # Build ordered index lists per patient
    pid_indices: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(pids):
        pid_indices[pid].append(i)

    for pid, idxs in pid_indices.items():
        # Sort by disease_duration within patient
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
            # Manual OLS (no sklearn dependency, handles edge cases)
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
