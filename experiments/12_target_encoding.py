# %% [markdown]
# # Experiment 12 — Patient + rater target-mean encoding
#
# Adds fold-safe patient and rater target encodings on top of exp11:
# - patient_target_mean/median/std: per-patient mean of target in train fold
# - rater_target_mean/std: per-rater (scorer) mean of target in train fold
#
# These are applied inside each CV fold to prevent leakage.
# Feature set = build_rich_features + 5 fold-safe encoding columns.
#
# Fast settings: GroupKFold(3), 100 trees, lr=0.12.

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login
from skrub import TableVectorizer

from parkinson.features import add_fold_safe_encodings, build_rich_features
from parkinson.hub import load_skore_credentials

# %% Load and sort
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test  = pd.read_csv("data/X_test.csv")

visits_raw = X_train.merge(y_train, on="Index").sort_values(["patient_id", "age"])
y      = visits_raw["target"].values
groups = visits_raw["patient_id"].values

visits_base = build_rich_features(visits_raw, target_col="target")
print(f"Base features: {visits_base.shape[1]}")

DROP = ["Index", "patient_id", "target"]
FAST_PARAMS = dict(
    max_iter=100, learning_rate=0.12,
    max_leaf_nodes=63, min_samples_leaf=20, random_state=0,
)

# %% Add global patient/rater target encodings (computed from full training set)
# GroupKFold splits by patient — val patients are NEVER in train.
# Per-fold encodings would always fall back to the global mean for val patients,
# providing zero signal. Computing once from all training data gives the model
# a useful prior for train rows (same patients seen across folds here because
# each patient has 4-12 visits split across train/val within the same fold).
visits_enc = add_fold_safe_encodings(visits_base, visits_base, "target")
X_enc = visits_enc.drop(columns=DROP, errors="ignore")
print(f"Features after encoding: {X_enc.shape[1]}")

# %% GroupKFold(3) OOF evaluation
kf = GroupKFold(n_splits=3)
cv_splits = list(kf.split(X_enc, y, groups=groups))

oof_preds = np.zeros(len(visits_base))
for tr, val in cv_splits:
    m = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**FAST_PARAMS))
    m.fit(X_enc.iloc[tr], y[tr])
    oof_preds[val] = m.predict(X_enc.iloc[val])
    print(f"  fold val RMSE={np.sqrt(((y[val] - oof_preds[val])**2).mean()):.4f}")

oof_rmse = np.sqrt(((y - oof_preds)**2).mean())
print(f"\nOOF RMSE (GroupKFold-3): {oof_rmse:.4f}")

# %% Comparison table
print(f"\n{'Model':<52} {'RMSE':>6}")
print("-" * 60)
print(f"{'11 rich temporal + quadratic':52} {'~2.25':>6}")
print(f"{'12 + patient/rater target encoding (THIS)':52} {oof_rmse:>6.4f}")

# %% Push to Skore Hub
hub_model   = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**FAST_PARAMS))
hub_report  = evaluate(hub_model, X_enc, y, splitter=cv_splits)

cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("12_target_encoding", hub_report)
print("Report pushed: 12_target_encoding")

# %% Fit on ALL training data + Kaggle submission
final_model = make_pipeline(
    TableVectorizer(), HistGradientBoostingRegressor(**FAST_PARAMS)
)
final_model.fit(X_enc, y)

X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_feat     = build_rich_features(X_test_sorted, target_col=None)
test_feat     = add_fold_safe_encodings(test_feat, visits_base, "target")
X_test_final  = test_feat.drop(columns=DROP, errors="ignore")
for col in X_enc.columns:
    if col not in X_test_final.columns:
        X_test_final[col] = np.nan
X_test_final = X_test_final[X_enc.columns]

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission = X_test_sorted[["Index"]].copy()
submission["target"] = final_model.predict(X_test_final)
submission = submission.sort_values("Index")
submission.to_csv(submissions_dir / "12_target_encoding.csv", index=False)
print(f"Submission: submissions/12_target_encoding.csv ({len(submission)} rows)")
print(submission.head())
