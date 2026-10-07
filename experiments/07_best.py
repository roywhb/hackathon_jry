# %% [markdown]
# # Experiment 07 — Final comparison and best model submission
#
# All previous experiments used GroupKFold(5) so their RMSE scores are
# directly comparable. This script:
#   1. Re-evaluates every model in a single run under identical splits.
#   2. Picks the best (lowest mean RMSE) and fits it on the full training set.
#   3. Generates `submissions/07_best.csv` for Kaggle upload.
#   4. Pushes the best model's report to Skore Hub as `07_best`.

# %% Imports
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login
from skrub import TableVectorizer

from parkinson.hub import load_skore_credentials

# %% Load data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test = pd.read_csv("data/X_test.csv")

visits = X_train.merge(y_train, on="Index")
y = visits["target"]

# %% Feature sets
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
X_full = visits.drop(columns=["Index", "patient_id", "target"])

# %% Grouped CV splits
groups = visits["patient_id"]
cv_num = list(GroupKFold(n_splits=5).split(X_numeric, y, groups=groups))
cv_full = list(GroupKFold(n_splits=5).split(X_full, y, groups=groups))

# %% Models
dummy = DummyRegressor(strategy="mean")
ridge = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=1.0))
hgbr = HistGradientBoostingRegressor(random_state=0)
tabular = make_pipeline(
    TableVectorizer(),
    HistGradientBoostingRegressor(random_state=0),
)

# %% Evaluate all models
print("Evaluating all models under GroupKFold(5)…")

r_dummy = evaluate(dummy, X_numeric, y, splitter=cv_num)
r_ridge = evaluate(ridge, X_numeric, y, splitter=cv_num)
r_hgbr = evaluate(hgbr, X_numeric, y, splitter=cv_num)
r_tabular = evaluate(tabular, X_full, y, splitter=cv_full)

rmse_dummy = float(r_dummy.metrics.rmse().iloc[0, 0])
rmse_ridge = float(r_ridge.metrics.rmse().iloc[0, 0])
rmse_hgbr = float(r_hgbr.metrics.rmse().iloc[0, 0])
rmse_tabular = float(r_tabular.metrics.rmse().iloc[0, 0])

print(f"\n{'Model':<30} {'RMSE (mean, grouped CV)':>24}")
print("-" * 56)
print(f"{'01 Dummy':30} {'16.50 (from 03)':>24}")
print(f"{'02 Ridge (random split)':30} {'10.60 (from 02, biased)':>24}")
print(f"{'03 Dummy (grouped CV)':30} {rmse_dummy:>24.4f}")
print(f"{'03 Ridge (grouped CV)':30} {rmse_ridge:>24.4f}")
print(f"{'04 HGBR numeric':30} {rmse_hgbr:>24.4f}")
print(f"{'05 Tabular (+ categoricals)':30} {rmse_tabular:>24.4f}")

# %% Pick the best model
scores = {
    "dummy_numeric": (rmse_dummy, dummy, X_numeric, feature_cols, "numeric"),
    "ridge_numeric": (rmse_ridge, ridge, X_numeric, feature_cols, "numeric"),
    "hgbr_numeric": (rmse_hgbr, hgbr, X_numeric, feature_cols, "numeric"),
    "tabular_full": (rmse_tabular, tabular, X_full, None, "full"),
}
best_name = min(scores, key=lambda k: scores[k][0])
best_rmse, best_model, best_X, best_cols, best_mode = scores[best_name]
print(f"\nBest model: {best_name}  RMSE={best_rmse:.4f}")

# %% Evaluate best model standalone for Hub report
best_cv = cv_full if best_mode == "full" else cv_num
best_report = evaluate(best_model, best_X, y, splitter=best_cv)

# %% Push to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("07_best", best_report)
print("Report pushed: 07_best")

# %% Fit on ALL training data and generate Kaggle submission
final = clone(best_model).fit(best_X, y)

if best_mode == "full":
    X_test_pred = X_test.drop(columns=["Index", "patient_id"], errors="ignore")
else:
    X_test_pred = X_test[best_cols]

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)

submission = X_test[["Index"]].copy()
submission["target"] = final.predict(X_test_pred)
submission.to_csv(submissions_dir / "07_best.csv", index=False)
print(f"Submission written to submissions/07_best.csv  ({len(submission)} rows)")
print(submission.head())
