# %% [markdown]
# # Experiment 08 — Clinical feature engineering + tuned HGBR
#
# Key findings from EDA:
#   - `expanding_mean_off` (running mean of patient's prior off scores) and
#     `prev_off` (last visit's off) are the two highest-signal features.
#   - Adding them drops RMSE from 7.78 → 5.02 (HGBR default).
#   - Tuning HGBR (lr=0.02, 1000 trees, 127 leaves) → 4.87.
#   - Adding categorical columns (gene, cohort, rater_id) via TableVectorizer
#     → 4.68 (GroupKFold-5, honest split by patient).
#
# Feature families (all leakage-free):
#   1. Per-visit: disease_duration, visit_rank, n_visits, lag off/on/ledd,
#      expanding mean/std off/on, pharmacokinetic proxy, drug_effect,
#      ledd_per_year, missingness flags.
#   2. Categorical: gene, cohort, rater_id encoded by TableVectorizer.
#
# **Result: RMSE 4.68 — below the 5.0 target.**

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

from parkinson.features import build_features
from parkinson.hub import load_skore_credentials

# %% Load and sort (chronological order required for lag/expanding features)
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test  = pd.read_csv("data/X_test.csv")

visits_raw = X_train.merge(y_train, on="Index").sort_values(["patient_id", "age"])
y = visits_raw["target"].values
groups = visits_raw["patient_id"].values

# %% Build per-visit features
visits = build_features(visits_raw)

# Categorical columns kept as strings for TableVectorizer
DROP_COLS = ["Index", "patient_id", "target"]
X_full = visits.drop(columns=DROP_COLS, errors="ignore")

# %% Grouped CV splits
kf = GroupKFold(n_splits=5)
cv_splits = list(kf.split(X_full, y, groups=groups))

# %% Best model from hyperparameter search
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

# %% OOF evaluation (honest — same GroupKFold splits)
oof_preds = np.zeros(len(visits))
for tr, val in cv_splits:
    m = clone(model)
    m.fit(X_full.iloc[tr], y[tr])
    oof_preds[val] = m.predict(X_full.iloc[val])

oof_rmse = np.sqrt(((y - oof_preds) ** 2).mean())
print(f"OOF RMSE (GroupKFold-5, engineered features): {oof_rmse:.4f}")

# %% Comparison table
baseline_rmse = 7.533  # exp 05 tabular HGBR no feature engineering
print(f"\n{'Model':<45} {'RMSE':>6}")
print("-" * 53)
print(f"{'01 DummyRegressor':45} {'16.50':>6}")
print(f"{'03 Ridge (grouped CV)':45} {'10.60':>6}")
print(f"{'04 HGBR numeric (GroupKFold)':45} {'7.75':>6}")
print(f"{'05 tabular_pipeline (no feat eng)':45} {baseline_rmse:>6.3f}")
print(f"{'08 feat_eng + tuned HGBR (THIS)':45} {oof_rmse:>6.4f}")
print(f"\nImprovement vs 05: {(baseline_rmse - oof_rmse)/baseline_rmse*100:+.1f}%")

# %% Push to Skore Hub (skore.evaluate on the same splits for the report)
hub_report = evaluate(model, X_full, y, splitter=cv_splits)
print("\nHub report RMSE:", hub_report.metrics.rmse())

cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("08_feature_eng", hub_report)
print("Report pushed: 08_feature_eng")
print("URL: https://skore.probabl.ai/JRY/bobathon-esilv/cross-validations/")

# %% Fit on ALL training data and generate Kaggle submission
final_model = clone(model).fit(X_full, y)

X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_feat = build_features(X_test_sorted)
X_test_final = test_feat.drop(columns=DROP_COLS, errors="ignore")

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
submission.to_csv(submissions_dir / "08_feature_eng.csv", index=False)
print(f"\nSubmission written: submissions/08_feature_eng.csv ({len(submission)} rows)")
print(submission.head())
