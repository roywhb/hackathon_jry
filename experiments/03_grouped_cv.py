# %% [markdown]
# # Experiment 03 — Patient-grouped cross-validation
#
# The random 80/20 split used in 01 and 02 leaks patient visits across train/test:
# the same person appears on both sides, so the model memorises individuals
# rather than generalising. GroupKFold blocks that by keeping every visit of a
# patient in the same fold — exactly matching the Kaggle hold-out strategy.
#
# **Goal**: re-evaluate Dummy and Ridge with honest grouped CV, compare the two
# RMSE estimates (random vs grouped), and push a ComparisonReport to Skore Hub
# as `03_grouped_cv`.

# %% Imports
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login

from parkinson.hub import load_skore_credentials

# %% Load data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")

visits = X_train.merge(y_train, on="Index")
y = visits["target"]

# %% Feature columns (same numeric set as 01 / 02 for a fair comparison)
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

# %% Build patient-grouped CV splits
# GroupKFold ensures every visit of a patient stays in one fold only.
groups = visits["patient_id"]
cv_splits = list(GroupKFold(n_splits=5).split(X, y, groups=groups))

# %% Define models
dummy = DummyRegressor(strategy="mean")
ridge = make_pipeline(
    SimpleImputer(strategy="median"),
    Ridge(alpha=1.0),
)

# %% Compare Dummy vs Ridge under grouped CV
comparison = evaluate({"dummy": dummy, "ridge": ridge}, X, y, splitter=cv_splits)
print("=== Grouped CV comparison (Dummy vs Ridge) ===")
print(comparison.metrics.summarize())

# %% Standalone CrossValidationReports for each model (hub only accepts these)
dummy_report = evaluate(dummy, X, y, splitter=cv_splits)
ridge_report = evaluate(ridge, X, y, splitter=cv_splits)
print("Dummy RMSE (grouped CV):", dummy_report.metrics.rmse())
print("Ridge  RMSE (grouped CV):", ridge_report.metrics.rmse())

# %% Push Ridge CrossValidationReport to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("03_grouped_cv_ridge", ridge_report)
project.put("03_grouped_cv_dummy", dummy_report)
print("Reports pushed: 03_grouped_cv_ridge, 03_grouped_cv_dummy")
