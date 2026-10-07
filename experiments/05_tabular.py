# %% [markdown]
# # Experiment 05 — skrub tabular_pipeline: mixed types
#
# Experiments 03–04 only used numeric columns.  The dataset also carries
# string columns (`gene`, `cohort`, `rater_id`) that encode clinical and
# protocol information. Ridge cannot read strings; HGBR needs them as
# pandas `category`.  skrub's `tabular_pipeline` wraps a `TableVectorizer`
# that chooses the right encoder per column automatically:
#   - low-cardinality strings  → one-hot
#   - high-cardinality strings → StringEncoder (dense embedding)
#   - numerics                 → pass-through (NaNs preserved for HGBR)
#
# `Index` and `patient_id` are identifiers, not clinical features; dropping
# them prevents the model from memorising individuals.
#
# **Goal**: show that adding categorical columns improves over numeric-only
# HGBR; push the report to Skore Hub as `05_tabular`.

# %% Imports
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login
from skrub import TableVectorizer

from parkinson.hub import load_skore_credentials

# %% Load data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")

visits = X_train.merge(y_train, on="Index")
y = visits["target"]

# %% Full feature set — drop identifiers and target only
# rater_id, gene, cohort are included for the first time here.
X_full = visits.drop(columns=["Index", "patient_id", "target"])

# %% Numeric-only X for a direct comparison with experiment 04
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
X_numeric = visits[feature_cols]

# %% Grouped CV splits (keyed on full index, same patients)
groups = visits["patient_id"]
cv_splits_full = list(GroupKFold(n_splits=5).split(X_full, y, groups=groups))
cv_splits_num = list(GroupKFold(n_splits=5).split(X_numeric, y, groups=groups))

# %% Models
hgbr_numeric = HistGradientBoostingRegressor(random_state=0)
tabular = make_pipeline(
    TableVectorizer(),
    HistGradientBoostingRegressor(random_state=0),
)

# %% Evaluate numeric HGBR (baseline for comparison)
hgbr_num_report = evaluate(hgbr_numeric, X_numeric, y, splitter=cv_splits_num)
print("HGBR numeric RMSE:", hgbr_num_report.metrics.rmse())

# %% Evaluate tabular pipeline (full feature set)
tabular_report = evaluate(tabular, X_full, y, splitter=cv_splits_full)
print("Tabular pipeline RMSE:", tabular_report.metrics.rmse())

# %% Push tabular report to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("05_tabular", tabular_report)
print("Report pushed: 05_tabular")
