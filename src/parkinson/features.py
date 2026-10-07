"""Clinical feature engineering for the Parkinson true-OFF prediction task.

Two families of features:

1. **Per-visit** (safe to compute on any row independently):
   disease_duration, visit-order proxies, pharmacokinetic approximation,
   missingness indicators, off/on derived quantities.

2. **Patient-level aggregates** (must be computed *fold-aware* to avoid
   leakage — see `add_patient_aggregates`):
   mean/median/std of observed `off`, `on`, `ledd` per patient.

Call `build_features(df)` to add the per-visit features.
Call `add_patient_aggregates(df_train, df_target)` separately inside each
fold on the train split only, then map the result onto the val/test split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with per-visit engineered features appended.

    Safe to call on train, validation, or test data independently —
    no patient-level statistics are computed here.
    """
    df = df.copy()

    # ── Temporal progression ────────────────────────────────────────────────
    df["disease_duration"] = df["age"] - df["age_at_diagnosis"]
    # Visit rank within patient (requires sorting by age upstream)
    df["visit_number"] = df.groupby("patient_id").cumcount()

    # ── Pharmacokinetic proxy ───────────────────────────────────────────────
    # Levodopa blood concentration decays roughly as C = LEDD × exp(−λ·t).
    # λ ≈ 0.15 h⁻¹ (half-life ~4.6 h) is a ballpark from PK literature.
    # When time_since_intake_off is missing the concentration is unknown;
    # we keep NaN so HGBR can route it as a separate branch.
    lam = 0.15
    df["levo_conc_off"] = df["ledd"] * np.exp(-lam * df["time_since_intake_off"])
    df["levo_conc_on"] = df["ledd"] * np.exp(-lam * df["time_since_intake_on"])
    # Difference: how much drug effect wore off between ON and OFF exam
    df["levo_conc_diff"] = df["levo_conc_off"] - df["levo_conc_on"]

    # ── ON/OFF derived quantities ───────────────────────────────────────────
    df["drug_effect"] = df["off"] - df["on"]          # amplitude of fluctuation
    df["off_on_ratio"] = df["off"] / (df["on"] + 1)   # relative improvement
    df["ledd_per_year"] = df["ledd"] / (df["disease_duration"] + 0.01)

    # ── Lag features: previous visit's observed scores ──────────────────────
    # Sorted by patient + age upstream; shift(1) gives the immediately
    # preceding visit.  NaN for the first visit of each patient.
    df["prev_off"] = df.groupby("patient_id")["off"].shift(1)
    df["prev_on"] = df.groupby("patient_id")["on"].shift(1)
    df["prev_ledd"] = df.groupby("patient_id")["ledd"].shift(1)

    # ── Missingness indicators ──────────────────────────────────────────────
    df["off_missing"] = df["off"].isna().astype("int8")
    df["on_missing"] = df["on"].isna().astype("int8")
    df["ledd_missing"] = df["ledd"].isna().astype("int8")
    df["time_off_missing"] = df["time_since_intake_off"].isna().astype("int8")

    return df


def add_patient_aggregates(
    df: pd.DataFrame,
    agg_source: pd.DataFrame,
) -> pd.DataFrame:
    """Append patient-level aggregate features to `df`.

    Parameters
    ----------
    df :
        DataFrame to enrich (any split — train, val, or test).
    agg_source :
        DataFrame from which to compute aggregates — must be the **train
        fold only** to prevent leakage.  Typically the rows NOT in the
        current validation fold.

    Returns
    -------
    DataFrame with new columns: patient_mean_off, patient_median_off,
    patient_std_off, patient_mean_on, patient_median_on, patient_mean_ledd.
    Unknown patients (test set) get the global mean of agg_source.
    """
    df = df.copy()

    aggs: dict[str, pd.Series] = {}
    for col in ["off", "on", "ledd"]:
        for func in ["mean", "median"]:
            key = f"patient_{func}_{col}"
            aggs[key] = agg_source.groupby("patient_id")[col].agg(func)
    aggs["patient_std_off"] = agg_source.groupby("patient_id")["off"].std()

    for key, series in aggs.items():
        global_fallback = series.mean()
        df[key] = df["patient_id"].map(series).fillna(global_fallback)

    return df
