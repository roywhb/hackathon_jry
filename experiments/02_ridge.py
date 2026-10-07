# %% [markdown]
# # Experiment 02 — Ridge linear model vs dummy
#
# A median-imputed Ridge regression on the numeric clinical features.
# Compared directly against the dummy mean baseline (`01_dummy`) using the
# same random 80/20 holdout so the RMSE numbers are on the same footing.
#
# **Goal**: show that numeric features carry signal, push a comparison report
# to Skore Hub as `02_ridge`, and write `submissions/02_ridge.csv`.

# %% Imports
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login

from parkinson.hub import load_skore_credentials

# %% Load data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test = pd.read_csv("data/X_test.csv")

visits = X_train.merge(y_train, on="Index")
y = visits["target"]

# %% Feature columns
# Numeric clinical features only — Ridge cannot handle strings or NaNs
# directly, so we median-impute. Categorical columns (gene, cohort, rater_id)
# are left out here; they join in a later experiment via tabular_pipeline.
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

# %% Define models
dummy = DummyRegressor(strategy="mean")

ridge = make_pipeline(
    SimpleImputer(strategy="median"),
    Ridge(alpha=1.0),
)

# %% Evaluate both on the same random 80/20 holdout (comparison for inspection)
comparison = evaluate({"dummy": dummy, "ridge": ridge}, X, y)
print(comparison.metrics.summarize())

# %% Also evaluate Ridge alone so we can push an EstimatorReport to the hub
ridge_report = evaluate(ridge, X, y)
print("Ridge RMSE:", ridge_report.metrics.rmse())

# %% Push Ridge EstimatorReport to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("02_ridge", ridge_report)

# %% Generate Kaggle submission file (Ridge fit on all training visits)
final = clone(ridge).fit(X, y)

submission = X_test[["Index"]].copy()
submission["target"] = final.predict(X_test[feature_cols])

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission.to_csv(submissions_dir / "02_ridge.csv", index=False)
print("Submission written to submissions/02_ridge.csv")
print(submission.head())
