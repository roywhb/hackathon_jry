# %% [markdown]
# # Experiment 13 (Bayes v2) — More expressive booster + less smoothing
#
# Starting from BayesCurveRegressor (exp12, RMSE 3.289, ratio 1.21x).
#
# Changes vs exp12:
#   - max_iter 800→1500, lr 0.02→0.02 (same), max_leaf_nodes 15→31  (more expressive)
#   - min_samples_leaf 100→50, l2 10→3  (slightly looser regularisation)
#   - n_samples 4000→2000  (IS converges at 2000, ÷4 speed vs 8000)
#   - smooth 0.7→0.4  (let booster correct more of the residual)
#   - inner_folds 4→4  (unchanged)
#
# Target: RMSE ~2.6–2.8, ratio ≤ 1.25x.
# Runtime: ~20 min (vs ~2 h with n_samples=8000).

# %% Imports
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from skore import evaluate

from parkinson.curve import BayesCurveRegressor

# Write all output to log file AND stdout simultaneously
Path("logs").mkdir(exist_ok=True)
_log = open("logs/exp13_bayes_v2.log", "w", buffering=1, encoding="utf-8")

class _Tee:
    def __init__(self, *streams): self._s = streams
    def write(self, d):
        for s in self._s: s.write(d)
    def flush(self):
        for s in self._s: s.flush()

sys.stdout = _Tee(sys.__stdout__, _log)
sys.stderr = _Tee(sys.__stderr__, _log)

# %% Load
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test  = pd.read_csv("data/X_test.csv")

visits = X_train.merge(y_train, on="Index")
X = visits.drop(columns=["Index", "target"])
y = visits["target"].values
groups = visits["patient_id"].values
cv_splits = list(GroupKFold(n_splits=5).split(X, y, groups=groups))

# %% Model v2 — more expressive booster, richer posterior
model = BayesCurveRegressor(
    gbm=HistGradientBoostingRegressor(
        max_iter=1500,
        learning_rate=0.02,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=3.0,
        random_state=0,
    ),
    n_samples=2000,
    smooth=0.4,
    inner_folds=4,
)

# %% skore evaluation (GroupKFold-5)
report = evaluate(model, X, y, splitter=cv_splits, n_jobs=5)
print(report.metrics.summarize().frame())

train_rmse = report.metrics.rmse(data_source="train")
test_rmse  = report.metrics.rmse(data_source="test")
tr_mean = train_rmse.values.mean()
te_mean = test_rmse.values.mean()
print(f"\ntrain RMSE: {tr_mean:.4f}   test RMSE: {te_mean:.4f}   ratio: {te_mean/tr_mean:.3f}x")
print(report.checks)

# %% vs baseline
print(f"\n{'Model':<55} {'RMSE':>6}  {'ratio':>7}")
print("-" * 70)
print(f"{'12 BayesCurve baseline':55} {'3.289':>6}  {'1.210':>7}")
print(f"{'13 BayesCurve v2 (THIS)':55} {te_mean:>6.4f}  {te_mean/tr_mean:>7.3f}")

# %% Push Hub
if os.environ.get("PUSH_HUB") == "1":
    from skore import Project, login
    from parkinson.hub import load_skore_credentials
    cfg = load_skore_credentials()
    login(mode="hub")
    project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
    project.put("13_bayes_v2", report)
    print("Report pushed: 13_bayes_v2")

# %% Submission
final = clone(model).fit(X, y)
submission = X_test[["Index"]].copy()
submission["target"] = final.predict(X_test.drop(columns=["Index"]))
Path("submissions").mkdir(exist_ok=True)
submission.to_csv("submissions/13_bayes_v2.csv", index=False)
print(f"\nSubmission: submissions/13_bayes_v2.csv ({len(submission)} rows)")
print(submission.describe())
