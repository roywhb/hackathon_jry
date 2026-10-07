# %% [markdown]
# # Experiment 09 — Per-patient linear trend features + HGBR
#
# Key discovery from exp 08 residual analysis:
#   - The error by visit_rank drops sharply from visit 0 (4.12) to visit 1 (3.20)
#     and plateaus around 3.4 — the model struggles most on new patients.
#   - Adding a per-patient OLS trend (slope + intercept from *prior* visits)
#     as input features drops RMSE from 4.68 → 3.09 in ablation.
#   - MLP (sklearn) is *worse* than HGBR on this data: 5.16 vs 4.75.
#     The structure is tabular + temporal, not image/sequence — HGBR wins.
#
# Why the trend features work without leakage:
#   For visit i, trend_pred = slope * disease_duration_i + intercept,
#   where slope/intercept are fit on visits 0..i-1 only (expanding OLS).
#   First 2 visits get NaN; HGBR routes them as a separate branch.
#   Test patients (no prior target) also get NaN — same routing.
#
# **Target: RMSE ~ 3.0 (GroupKFold-5)**

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login
from skrub import TableVectorizer

from parkinson.features import add_patient_trend_features, build_features
from parkinson.hub import load_skore_credentials

# %% Load and sort
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test  = pd.read_csv("data/X_test.csv")

visits_raw = X_train.merge(y_train, on="Index").sort_values(["patient_id", "age"])
y      = visits_raw["target"].values
groups = visits_raw["patient_id"].values

# %% Build features
# Step 1: per-visit features (lag, expanding windows, PK proxy, etc.)
visits = build_features(visits_raw)

# Step 2: per-patient linear trend from prior target values (expanding OLS)
visits = add_patient_trend_features(visits, target_col="target")

DROP   = ["Index", "patient_id", "target"]
X_full = visits.drop(columns=DROP, errors="ignore")

# %% GroupKFold CV
kf = GroupKFold(n_splits=5)
cv_splits = list(kf.split(X_full, y, groups=groups))

# %% Model — same tuned HGBR as exp 08
best_params = dict(
    max_iter=1000,
    learning_rate=0.02,
    max_leaf_nodes=127,
    min_samples_leaf=10,
    random_state=0,
)
model = make_pipeline(
    TableVectorizer(),
    HistGradientBoostingRegressor(**best_params),
)

# %% OOF evaluation
oof_preds = np.zeros(len(visits))
for tr, val in cv_splits:
    m = clone(model)
    m.fit(X_full.iloc[tr], y[tr])
    oof_preds[val] = m.predict(X_full.iloc[val])

oof_rmse = np.sqrt(((y - oof_preds) ** 2).mean())
print(f"OOF RMSE (GroupKFold-5, trend features): {oof_rmse:.4f}")

# %% Comparison table
print(f"\n{'Model':<50} {'RMSE':>6}")
print("-" * 58)
print(f"{'01 DummyRegressor':50} {'16.50':>6}")
print(f"{'03 Ridge (grouped CV)':50} {'10.60':>6}")
print(f"{'04 HGBR numeric':50} {'7.75':>6}")
print(f"{'05 tabular_pipeline':50} {'7.53':>6}")
print(f"{'08 feat_eng + HGBR (exp/lag features)':50} {'4.68':>6}")
print(f"{'09 + per-patient linear trend (THIS)':50} {oof_rmse:>6.4f}")
print(f"\nImprovement vs 08: {(4.68 - oof_rmse)/4.68*100:+.1f}%")

# %% Push to Skore Hub
hub_report = evaluate(model, X_full, y, splitter=cv_splits)
print("\nHub RMSE:", hub_report.metrics.rmse())

cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("09_trend_features", hub_report)
print("Report pushed: 09_trend_features")

# %% Fit on ALL training data
final_model = clone(model).fit(X_full, y)

# %% Generate test features
# Test patients have no prior target history → trend features are all NaN.
# HGBR routes NaN through the branch it learned from training visits 0-1.
X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_feat = build_features(X_test_sorted)
test_feat = add_patient_trend_features(test_feat, target_col=None)  # NaN for test
X_test_final = test_feat.drop(columns=DROP, errors="ignore")

# Align columns
for col in X_full.columns:
    if col not in X_test_final.columns:
        X_test_final[col] = np.nan
X_test_final = X_test_final[X_full.columns]

# %% Write submission
submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission = X_test_sorted[["Index"]].copy()
submission["target"] = final_model.predict(X_test_final)
submission = submission.sort_values("Index")
submission.to_csv(submissions_dir / "09_trend_features.csv", index=False)
print(f"\nSubmission: submissions/09_trend_features.csv ({len(submission)} rows)")
print(submission.head())
