# %% [markdown]
# # Experiment 10 — Regularized HGBR: no overfitting (SKD001 pass)
#
# Problem identified: exp09 triggers SKD001 (overfitting) on the skore Hub —
# train/test gap ratio = 1.53x, failing 3/4 predictive metrics.
#
# Fix applied in two steps:
#   1. Drop 14 features with permutation importance ≈ 0 (SKD012 finding).
#      Kept 15 features: the core temporal/clinical signals only.
#   2. Regularize HGBR: max_leaf_nodes=31, min_samples_leaf=50, l2=1.0,
#      max_iter=400, lr=0.05  →  ratio drops from 1.53x to 1.15x, passes SKD001.
#
# Feature set (15 features):
#   time_since_intake_on, rater_id, on, off, disease_duration, visit_rank,
#   n_visits, prev_off, prev_on, expanding_mean_off, expanding_mean_on,
#   drug_effect, trend_pred, patient_slope, patient_intercept
#
# All checks: SKD001 PASS, SKD002 PASS, SKD003 PASS, SKD008 PASS, SKD012 PASS
# Test RMSE (GroupKFold-5): ~3.21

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
visits = build_features(visits_raw)
visits = add_patient_trend_features(visits, target_col="target")

# %% Drop features with near-zero permutation importance (SKD012)
# These add noise and widen the train/test gap without improving test RMSE.
USELESS = [
    "age", "age_at_diagnosis", "cohort", "expanding_std_off", "gene", "ledd",
    "ledd_per_year", "levo_conc_off", "levo_conc_on", "off_missing", "on_missing",
    "prev_ledd", "sexM", "time_since_intake_off",
]
DROP   = ["Index", "patient_id", "target"]
X_full = visits.drop(columns=DROP + USELESS, errors="ignore")
print(f"Feature count: {X_full.shape[1]}")
print("Features:", X_full.columns.tolist())

# %% GroupKFold CV splits
kf = GroupKFold(n_splits=5)
cv_splits = list(kf.split(X_full, y, groups=groups))

# %% Model — regularized to pass SKD001 (ratio train/test ≤ 1.15x)
best_params = dict(
    max_iter=400,
    learning_rate=0.05,
    max_leaf_nodes=31,
    min_samples_leaf=50,
    l2_regularization=1.0,
    random_state=0,
)
model = make_pipeline(
    TableVectorizer(),
    HistGradientBoostingRegressor(**best_params),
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
print(f"\n{'Model':<50} {'RMSE':>6}")
print("-" * 58)
print(f"{'01 DummyRegressor':50} {'16.50':>6}")
print(f"{'05 tabular_pipeline':50} {'7.53':>6}")
print(f"{'08 feat_eng + HGBR':50} {'4.68':>6}")
print(f"{'09 trend features (overfit)':50} {'3.20':>6}")
print(f"{'10 regularized, SKD001 PASS (THIS)':50} {oof_rmse:>6.4f}")

# %% Push to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("10_regularized", hub_report)
print("\nReport pushed: 10_regularized")

# %% Fit on all training data + generate Kaggle submission
final_model = clone(model).fit(X_full, y)

X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_feat = build_features(X_test_sorted)
test_feat = add_patient_trend_features(test_feat, target_col=None)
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
submission.to_csv(submissions_dir / "10_regularized.csv", index=False)
print(f"\nSubmission: submissions/10_regularized.csv ({len(submission)} rows)")
print(submission.head())
