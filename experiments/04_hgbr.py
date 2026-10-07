# %% [markdown]
# # Experiment 04 — HistGradientBoosting: missingness as signal
#
# Ridge required median imputation, which hides the fact that a missing `off`
# usually means the visit was ON-only (OFF exams are skipped because they are
# uncomfortable). HistGradientBoostingRegressor handles NaNs natively and can
# *learn* which direction to route a missing value — so the absence itself
# becomes a feature rather than noise to fill.
#
# Compared against Ridge under the same GroupKFold(5) splits so the numbers
# are directly comparable.
#
# **Goal**: show that keeping NaNs beats median imputation, push reports to
# Skore Hub as `04_hgbr` and the comparison as `04_vs_ridge`.

# %% Imports
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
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

# %% Feature columns — same numeric set as 03 for a fair head-to-head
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

# %% Grouped CV splits (same as 03)
groups = visits["patient_id"]
cv_splits = list(GroupKFold(n_splits=5).split(X, y, groups=groups))

# %% Define models
ridge = make_pipeline(
    SimpleImputer(strategy="median"),
    Ridge(alpha=1.0),
)
# NaNs passed straight through — no imputer needed
hgbr = HistGradientBoostingRegressor(random_state=0)

# %% Compare Ridge vs HGBR under grouped CV
comparison = evaluate({"ridge": ridge, "hgbr": hgbr}, X, y, splitter=cv_splits)
print("=== Ridge vs HistGradientBoosting (grouped CV, numeric features) ===")
print(comparison.metrics.summarize())

# %% Standalone HGBR report for the hub
hgbr_report = evaluate(hgbr, X, y, splitter=cv_splits)
print("HGBR RMSE (grouped CV):", hgbr_report.metrics.rmse())

# %% Push HGBR report to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("04_hgbr", hgbr_report)
print("Report pushed: 04_hgbr")
