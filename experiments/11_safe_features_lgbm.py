# %% [markdown]
# # Experiment 11 — Safe features only + LightGBM
#
# KEY FINDING from verify_prompt_claims.py:
#   - exp10 CV RMSE with trend_pred available : 3.21
#   - CV RMSE with trend_pred=NaN (true Kaggle condition): 5.31
#   - Gap = +2.11 — CV was MASSIVELY optimistic
#
# ROOT CAUSE: trend_pred is computed from *target* (true OFF), which is
# unavailable for Kaggle test patients. GroupKFold val patients have their own
# prior visits → trend_pred is available. Kaggle test patients have no targets
# at all → trend_pred = NaN for every row. The model learned on rich features
# but deploys with all-NaN for the 3 trend features.
#
# FIX: replace target-based features with OFF-based trend features.
# `off` (observed biased OFF) is available for all visits including test.
# Quadratic trend on prior `off` values + prev_off_trend_error are safe.
#
# NEW FEATURES (all safe — based on observed `off`, never on `target`):
#   quad_pred_off     : predicted `off` from OLS(off ~ dd + dd^2) on prior visits
#   lin_pred_off      : predicted `off` from OLS(off ~ dd) on prior visits
#   off_slope         : per-patient slope of off vs disease_duration
#   off_intercept     : per-patient intercept
#   prev_off_resid    : off[i-1] - lin_pred_off[i-1]  (correction term)
#
# REMOVED: trend_pred, patient_slope, patient_intercept (all target-based)
#
# MODEL: LightGBM (handles NaN natively, often 5-15% better than HGBR on
# structured tabular data, faster training).

# %% Imports
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login
from skrub import TableVectorizer

from parkinson.features import add_off_trend_features, build_features
from parkinson.hub import load_skore_credentials

# %% Load and sort
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test  = pd.read_csv("data/X_test.csv")

visits_raw = X_train.merge(y_train, on="Index").sort_values(["patient_id", "age"])
y      = visits_raw["target"].values
groups = visits_raw["patient_id"].values

# %% Build features
visits = build_features(visits_raw)
visits = add_off_trend_features(visits)   # safe: uses observed `off` only

# %% Feature set — target-based features removed, off-trend features added
USELESS = [
    "age", "age_at_diagnosis", "cohort", "expanding_std_off", "gene", "ledd",
    "ledd_per_year", "levo_conc_off", "levo_conc_on", "off_missing", "on_missing",
    "prev_ledd", "sexM", "time_since_intake_off",
    # removed: target-based (unavailable for Kaggle test)
    "trend_pred", "patient_slope", "patient_intercept",
]
DROP   = ["Index", "patient_id", "target"]
X_full = visits.drop(columns=DROP + USELESS, errors="ignore")
print(f"Feature count: {X_full.shape[1]}")
print("Features:", X_full.columns.tolist())

# %% GroupKFold CV splits
kf = GroupKFold(n_splits=5)
cv_splits = list(kf.split(X_full, y, groups=groups))

# %% Model — LightGBM with regularization to target SKD001 PASS
lgbm_params = dict(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=50,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=0,
    verbose=-1,
)
model = make_pipeline(
    TableVectorizer(),
    lgb.LGBMRegressor(**lgbm_params),
)

# %% OOF RMSE + train/test gap
oof_preds = np.zeros(len(visits))
train_rmses, test_rmses = [], []
for tr, val in cv_splits:
    m = clone(model)
    m.fit(X_full.iloc[tr], y[tr])
    train_rmses.append(np.sqrt(((y[tr]  - m.predict(X_full.iloc[tr]))**2).mean()))
    oof_preds[val] = m.predict(X_full.iloc[val])
    test_rmses.append(np.sqrt(((y[val]  - oof_preds[val])**2).mean()))

oof_rmse = np.sqrt(((y - oof_preds)**2).mean())
train_mean = np.mean(train_rmses)
test_mean  = np.mean(test_rmses)
print(f"\nOOF RMSE: {oof_rmse:.4f}")
print(f"Train RMSE (mean): {train_mean:.4f}")
print(f"Test  RMSE (mean): {test_mean:.4f}")
print(f"Gap: {test_mean - train_mean:+.4f}   Ratio: {test_mean/train_mean:.2f}x")

# %% skore evaluate + check SKD001
hub_report = evaluate(model, X_full, y, splitter=cv_splits)
print("\n=== skore checks ===")
print(hub_report.checks)

# %% Comparison table
print(f"\n{'Model':<60} {'RMSE':>6}")
print("-" * 68)
print(f"{'01 DummyRegressor':60} {'16.50':>6}")
print(f"{'10 regularized HGBR + trend (CV optimistic!)':60} {'3.21':>6}")
print(f"{'10 true Kaggle estimate (trend=NaN)':60} {'5.31':>6}")
print(f"{'11 safe features + LightGBM (THIS)':60} {oof_rmse:>6.4f}")

# %% Push to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("11_safe_features_lgbm", hub_report)
print("\nReport pushed: 11_safe_features_lgbm")

# %% Fit on all training data + generate Kaggle submission
final_model = clone(model).fit(X_full, y)

X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_feat = build_features(X_test_sorted)
test_feat = add_off_trend_features(test_feat)   # safe: off available in test
X_test_final = test_feat.drop(columns=DROP + USELESS, errors="ignore")

# Align columns
for col in X_full.columns:
    if col not in X_test_final.columns:
        X_test_final[col] = np.nan
X_test_final = X_test_final[X_full.columns]

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission = X_test_sorted[["Index"]].copy()
submission["target"] = final_model.predict(X_test_final)
submission = submission.sort_values("Index")
submission.to_csv(submissions_dir / "11_safe_features_lgbm.csv", index=False)
print(f"\nSubmission: submissions/11_safe_features_lgbm.csv ({len(submission)} rows)")
print(submission.head())
