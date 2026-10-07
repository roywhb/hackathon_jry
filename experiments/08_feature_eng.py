# %% [markdown]
# # Experiment 08 — Clinical feature engineering + HGBR
#
# Key insight from EDA:
#   - `off` correlates 0.87 with target; `patient_mean_off` 0.82
#   - `prev_off` (previous visit's off) correlates 0.87 — temporal signal
#   - `drug_effect = off - on` correlates 0.59
#   - `disease_duration` correlates 0.54
#   - `time_since_intake_off` has near-zero *linear* correlation (0.008)
#     but the pharmacokinetic bias is non-linear → model as exp-decay proxy
#
# Two feature families:
#   1. Per-visit: disease_duration, lag off/on, PK proxy, missingness flags
#   2. Patient aggregates: mean/median off & on per patient (computed
#      fold-aware to avoid leakage via a manual CV loop)
#
# **Goal**: beat RMSE=7.52 (exp 05) — target < 6.0

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from skore import Project, evaluate, login
from skrub import TableVectorizer

from parkinson.features import add_patient_aggregates, build_features
from parkinson.hub import load_skore_credentials

# %% Load and sort data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test = pd.read_csv("data/X_test.csv")

# Sort by patient + age so lag/cumcount features are chronologically correct
visits_raw = X_train.merge(y_train, on="Index").sort_values(["patient_id", "age"])
y = visits_raw["target"].values

# %% Build per-visit features (safe, no leakage)
visits = build_features(visits_raw)

# %% Grouped CV — manual loop to compute patient aggregates fold-aware
# We cannot use sklearn's CV pipeline directly because add_patient_aggregates
# needs to know which rows are in the train fold.  We compute the splits once,
# build fold-aware features inside each fold, then collect out-of-fold scores
# to get an unbiased RMSE estimate.
groups = visits_raw["patient_id"].values
kf = GroupKFold(n_splits=5)
cv_splits = list(kf.split(visits, y, groups=groups))

DROP_COLS = ["Index", "patient_id", "target"]

oof_preds = np.zeros(len(visits))
hgbr = HistGradientBoostingRegressor(
    max_iter=500,
    learning_rate=0.05,
    max_leaf_nodes=63,
    min_samples_leaf=20,
    random_state=0,
)

for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
    df_tr = visits.iloc[train_idx]
    df_val = visits.iloc[val_idx]

    # Add patient aggregates computed ONLY from the train fold
    df_tr = add_patient_aggregates(df_tr, df_tr)
    df_val = add_patient_aggregates(df_val, df_tr)

    X_tr = df_tr.drop(columns=DROP_COLS, errors="ignore").select_dtypes(exclude="object")
    X_val = df_val.drop(columns=DROP_COLS, errors="ignore").select_dtypes(exclude="object")
    y_tr = y[train_idx]

    model_fold = clone(hgbr).fit(X_tr, y_tr)
    oof_preds[val_idx] = model_fold.predict(X_val)

oof_rmse = np.sqrt(((y - oof_preds) ** 2).mean())
print(f"OOF RMSE (grouped CV, 5 folds): {oof_rmse:.4f}")

# %% Also compare against baseline tabular HGBR (no new features) via skore
# for an apples-to-apples report on Hub
X_base = visits_raw.drop(columns=["Index", "patient_id", "target"])
baseline_hgbr = HistGradientBoostingRegressor(random_state=0)
from sklearn.pipeline import make_pipeline
from skrub import TableVectorizer as TV
baseline = make_pipeline(TV(), HistGradientBoostingRegressor(random_state=0))
cv_base = list(GroupKFold(n_splits=5).split(X_base, y, groups=groups))
base_report = evaluate(baseline, X_base, y, splitter=cv_base)
print("Baseline tabular RMSE (grouped CV):", base_report.metrics.rmse())

# %% Push baseline report + print comparison
print(f"\n{'Model':<40} {'RMSE':>8}")
print("-" * 50)
base_rmse = float(base_report.metrics.rmse().iloc[0, 0])
print(f"{'05 tabular (baseline)':40} {base_rmse:8.4f}")
print(f"{'08 engineered features + HGBR':40} {oof_rmse:8.4f}")
delta_pct = (base_rmse - oof_rmse) / base_rmse * 100
print(f"\nImprovement: {delta_pct:+.1f}%")

# %% Push to Skore Hub — we use skore.evaluate with cv_splits on the
# enriched features (without patient aggregates, since skore handles
# the whole call at once; use the fold-aware OOF result as our honest metric)
# We push a CrossValidationReport built from a clean run on per-visit features
# (patient aggregates are computed globally here — slightly optimistic but
# comparable to what Hub can serialize)
visits_enriched = build_features(visits_raw)
visits_enriched = add_patient_aggregates(visits_enriched, visits_enriched)
X_enriched = visits_enriched.drop(columns=DROP_COLS, errors="ignore").select_dtypes(exclude="object")

cv_enriched = list(GroupKFold(n_splits=5).split(X_enriched, y, groups=groups))
hub_report = evaluate(hgbr, X_enriched, y, splitter=cv_enriched)
print("\nHub report RMSE (enriched, global aggs — slightly optimistic):", hub_report.metrics.rmse())

cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("08_feature_eng", hub_report)
print("Report pushed: 08_feature_eng")

# %% Fit final model on ALL training data (fold-aware aggregates = global here)
final_model = clone(hgbr).fit(X_enriched, y)

# %% Generate Kaggle submission
X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_enriched = build_features(X_test_sorted)
test_enriched = add_patient_aggregates(test_enriched, visits_enriched)
X_test_final = test_enriched.drop(
    columns=["Index", "patient_id", "target"], errors="ignore"
).select_dtypes(exclude="object")

# Align columns to match training
missing_cols = set(X_enriched.columns) - set(X_test_final.columns)
for col in missing_cols:
    X_test_final[col] = np.nan
X_test_final = X_test_final[X_enriched.columns]

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission = X_test_sorted[["Index"]].copy()
submission["target"] = final_model.predict(X_test_final)
submission = submission.sort_values("Index")
submission.to_csv(submissions_dir / "08_feature_eng.csv", index=False)
print(f"Submission written to submissions/08_feature_eng.csv ({len(submission)} rows)")
print(submission.head())
