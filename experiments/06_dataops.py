# %% [markdown]
# # Experiment 06 — skrub DataOps: groups baked into the graph
#
# In experiment 05, the `cv_splits` list was built separately and passed to
# `evaluate`. Nothing stops you from later passing the wrong groups or
# computing splits on a differently filtered DataFrame.  skrub DataOps solves
# this by attaching the GroupKFold and `groups` column directly on the data
# graph node, so the split can never drift away from the features.
#
# The pipeline is identical to 05 (`TableVectorizer + HGBR`), so if the
# scores differ it reveals a data-alignment bug in 05, not a model change.
#
# `SkrubLearner.fit/predict` take an environment dict because the input is a
# named `var`, not a raw array — required for predicting `X_test` which has
# no `target` column.
#
# **Goal**: validate the DataOps pattern, confirm RMSE matches 05, push
# the report to Skore Hub as `06_dataops`, and generate the Kaggle CSV
# as `submissions/06_dataops.csv` for the final submission.

# %% Imports
from pathlib import Path

import pandas as pd
import skrub
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from skore import Project, evaluate, login

from parkinson.hub import load_skore_credentials

# %% Load data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test = pd.read_csv("data/X_test.csv")

visits = X_train.merge(y_train, on="Index")

# %% Build the DataOps graph
# mark_as_X bakes GroupKFold + groups into the graph so evaluate() needs no
# splitter= argument and the split cannot drift from the data.
data = skrub.var("visits", visits)
groups = data["patient_id"]

X_op = (
    data.drop("target", axis=1, errors="ignore")
    .skb.mark_as_X(
        cv=GroupKFold(n_splits=5),
        split_kwargs={"groups": groups},
    )
)
y_op = data["target"].skb.mark_as_y()

pred = (
    X_op
    .skb.apply(skrub.TableVectorizer())
    .skb.apply(HistGradientBoostingRegressor(random_state=0), y=y_op)
)

# %% Freeze the graph into a SkrubLearner so evaluate can run grouped CV
# The learner carries the GroupKFold + groups baked in by mark_as_X.
learner = pred.skb.make_learner()
report = evaluate(learner, data={"visits": visits})
print("DataOps RMSE (grouped CV):", report.metrics.rmse())

# %% Push report to Skore Hub
cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("06_dataops", report)
print("Report pushed: 06_dataops")

# %% Generate Kaggle submission file
# SkrubLearner.fit/predict take an environment dict; X_test has no `target`.
learner.fit({"visits": visits})
predictions = learner.predict({"visits": X_test})

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission = X_test[["Index"]].copy()
submission["target"] = predictions
submission.to_csv(submissions_dir / "06_dataops.csv", index=False)
print("Submission written to submissions/06_dataops.csv")
print(submission.head())
