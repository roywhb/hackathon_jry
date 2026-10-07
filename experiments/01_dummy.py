# %% [markdown]
# # Experiment 01 — Dummy mean baseline
#
# The laziest possible model: always predict the mean true-OFF score from training.
# This is the floor every subsequent model must beat.
#
# **Goal**: establish a reference RMSE, push an EstimatorReport to Skore Hub as
# `01_dummy`, and write `submissions/01_dummy.csv` for Kaggle upload.

# %% Imports
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from skore import Project, evaluate, login

from parkinson.hub import load_skore_credentials

# %% Load data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test = pd.read_csv("data/X_test.csv")

# Merge features and target on visit index to keep rows aligned.
visits = X_train.merge(y_train, on="Index")
y = visits["target"]

# %% Feature columns
# Numeric clinical features only — DummyRegressor ignores them all, but we
# still pass a consistent X so skore can align rows correctly.
feature_cols = [
    "sexM",
    "age_at_diagnosis",
    "age",
    "ledd",
    "time_since_intake_on",
    "time_since_intake_off",
    "on",
    "off",
]
X = visits[feature_cols]

# %% Evaluate dummy (random 80/20 row holdout — sufficient for a floor check)
dummy = DummyRegressor(strategy="mean")
report = evaluate(dummy, X, y)
print("Dummy RMSE (random split):", report.metrics.rmse())

# %% Push report to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("01_dummy", report)

# %% Generate Kaggle submission file
# Fit on ALL training visits, then predict the test set.
final = clone(dummy).fit(X, y)

submission = X_test[["Index"]].copy()
submission["target"] = final.predict(X_test[feature_cols])

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission.to_csv(submissions_dir / "01_dummy.csv", index=False)
print("Submission written to submissions/01_dummy.csv")
print(submission.head())
