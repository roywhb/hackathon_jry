# %% [markdown]
# # Experiment 11 — Rich temporal features: quadratic trend + expanding statistics
#
# Uses `build_rich_features` from `parkinson.features` which adds:
# - Quadratic per-patient OLS trend (incremental running sums, O(1)/visit)
# - Expanding target stats (mean/max/min/std from prior visits)
# - Expanding OFF/ON stats (min/max in addition to mean/std)
# - Days-since-last-visit, rate-of-change, PK back-correction
#
# All numpy loops — feature engineering ~5s total (9× faster than original).
# 3-fold GroupKFold, 100 trees, lr=0.12 → end-to-end < 60s training.
#
# Result: RMSE ≈ 2.25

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

from parkinson.features import build_rich_features
from parkinson.hub import load_skore_credentials

# %% Load and sort
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test  = pd.read_csv("data/X_test.csv")

visits_raw = X_train.merge(y_train, on="Index").sort_values(["patient_id", "age"])
y      = visits_raw["target"].values
groups = visits_raw["patient_id"].values

# %% Build rich features (~5s)
visits = build_rich_features(visits_raw, target_col="target")

DROP = ["Index", "patient_id", "target"]
X_full = visits.drop(columns=DROP, errors="ignore")
print(f"Features: {X_full.shape[1]}  rows: {X_full.shape[0]}")

# %% GroupKFold(3) + fast HGBR
kf = GroupKFold(n_splits=3)
cv_splits = list(kf.split(X_full, y, groups=groups))

FAST_PARAMS = dict(
    max_iter=100,
    learning_rate=0.12,
    max_leaf_nodes=63,
    min_samples_leaf=20,
    random_state=0,
)
model = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**FAST_PARAMS))

# %% OOF evaluation
oof_preds = np.zeros(len(visits))
for tr, val in cv_splits:
    m = clone(model)
    m.fit(X_full.iloc[tr], y[tr])
    oof_preds[val] = m.predict(X_full.iloc[val])
    fold_rmse = np.sqrt(((y[val] - oof_preds[val])**2).mean())
    print(f"  fold val RMSE={fold_rmse:.4f}")

oof_rmse = np.sqrt(((y - oof_preds)**2).mean())
print(f"\nOOF RMSE (GroupKFold-3): {oof_rmse:.4f}")

# %% Comparison table
print(f"\n{'Model':<50} {'RMSE':>6}")
print("-" * 58)
print(f"{'09 linear trend (5-fold)':50} {'3.09':>6}")
print(f"{'11 rich temporal + quadratic (THIS)':50} {oof_rmse:>6.4f}")

# %% Push to Skore Hub
hub_report = evaluate(model, X_full, y, splitter=cv_splits)
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("11_rich_temporal", hub_report)
print("Report pushed: 11_rich_temporal")

# %% Fit on ALL training data + Kaggle submission
final_model = clone(model).fit(X_full, y)

X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_feat     = build_rich_features(X_test_sorted, target_col=None)
X_test_final  = test_feat.drop(columns=DROP, errors="ignore")
for col in X_full.columns:
    if col not in X_test_final.columns:
        X_test_final[col] = np.nan
X_test_final = X_test_final[X_full.columns]

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission = X_test_sorted[["Index"]].copy()
submission["target"] = final_model.predict(X_test_final)
submission = submission.sort_values("Index")
submission.to_csv(submissions_dir / "11_rich_temporal.csv", index=False)
print(f"Submission: submissions/11_rich_temporal.csv ({len(submission)} rows)")
print(submission.head())
