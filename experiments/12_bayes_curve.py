# %% [markdown]
# # Experiment 12 — Bayesian patient curve + residual HGBR (leak-free)
#
# **Leak found in exp 09/10**: `add_patient_trend_features` regresses the
# *target* of earlier visits. In GroupKFold the validation patients get their
# own targets injected, while on Kaggle test these features are all NaN. The
# reported 3.21 was therefore optimistic and does not transfer to test.
#
# This experiment uses **only X columns** of a patient's visits at
# inference time (all visits of a test patient are given in X_test):
#
# 1. calibrate rater and intake-time multiplicative biases of `on`/`off`;
# 2. per-patient Bayesian posterior over a quadratic true-OFF curve
#    (conditional GMM prior, learned non-Gaussian noise densities);
# 3. regularised HGBR on the residual, posterior features cross-fitted;
# 4. per-patient quadratic smoothing of predictions.
#
# Everything that sees `target` is learned in `fit`, so skore's
# GroupKFold-by-patient evaluation is honest end to end.
#
# Expected: RMSE ~3.29, ratio ~1.21, SKD001 PASS.

# %% Imports
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from skore import evaluate

from parkinson.curve import BayesCurveRegressor

# %% Load
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test = pd.read_csv("data/X_test.csv")

visits = X_train.merge(y_train, on="Index")
X = visits.drop(columns=["Index", "target"])  # patient_id kept: needed to group visits, never a feature
y = visits["target"].values
groups = visits["patient_id"].values
cv_splits = list(GroupKFold(n_splits=5).split(X, y, groups=groups))

# %% Model
model = BayesCurveRegressor(
    gbm=HistGradientBoostingRegressor(
        max_iter=800, learning_rate=0.02, max_leaf_nodes=15,
        min_samples_leaf=100, l2_regularization=10.0, random_state=0,
    ),
    smooth=0.7,
)

# %% skore evaluation (GroupKFold-5 by patient)
report = evaluate(model, X, y, splitter=cv_splits, n_jobs=5)
print(report.metrics.summarize().frame())
print(report.checks)

# %% Train / test gap per fold (SKD001 guard)
train_rmse = report.metrics.rmse(data_source="train")
test_rmse = report.metrics.rmse(data_source="test")
print("train RMSE:\n", train_rmse)
print("test RMSE:\n", test_rmse)

# %% Optional push to Skore Hub (set PUSH_HUB=1)
if os.environ.get("PUSH_HUB") == "1":
    from skore import Project, login

    from parkinson.hub import load_skore_credentials

    cfg = load_skore_credentials()
    login(mode="hub")
    project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
    project.put("12_bayes_curve", report)
    print("Report pushed: 12_bayes_curve")

# %% Fit on all training visits + Kaggle submission
final = clone(model).fit(X, y)
submission = X_test[["Index"]].copy()
submission["target"] = final.predict(X_test.drop(columns=["Index"]))
Path("submissions").mkdir(exist_ok=True)
submission.to_csv("submissions/12_bayes_curve.csv", index=False)
print(submission.describe())
print(f"\nSubmission saved: submissions/12_bayes_curve.csv ({len(submission)} rows)")
