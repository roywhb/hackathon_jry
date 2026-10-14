# %% [markdown]
# # Experiment 13 — Two-stage model: impute missing off → predict target
#
# 42% of visits have no observed OFF score (corr=0.87 with target).
# Stage 1: predict missing `off` from on/ledd/temporal features (HGBR).
# Stage 2: use `off_imputed` as extra feature in the main HGBR.
#
# Off imputer fit on all training data (test patients are fully new anyway).
# Feature set = build_rich_features + off_imputed (50 features total).
# Fast settings: GroupKFold(3), 100 trees, lr=0.12.

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login
from skrub import TableVectorizer

from parkinson.features import build_rich_features
from parkinson.hub import load_skore_credentials

# %% Stage-1 off imputer
OFF_IMP_FEATS = [
    "on", "ledd", "disease_duration", "visit_rank", "age",
    "time_since_intake_on", "exp_mean_on", "exp_max_on", "exp_min_on",
    "prev_on", "drug_effect", "levo_conc_on", "sexM",
]


def fit_off_imputer(df_train: pd.DataFrame) -> HistGradientBoostingRegressor:
    mask = df_train["off"].notna()
    imp  = HistGradientBoostingRegressor(
        max_iter=80, learning_rate=0.12, max_leaf_nodes=31,
        min_samples_leaf=20, random_state=42,
    )
    imp.fit(df_train.loc[mask, OFF_IMP_FEATS], df_train.loc[mask, "off"].values)
    return imp


def apply_off_imputer(df, imp):
    df = df.copy()
    df["off_imputed"] = np.where(
        df["off"].notna(), df["off"],
        imp.predict(df[OFF_IMP_FEATS].copy()),
    )
    return df


# %% Load and sort
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test  = pd.read_csv("data/X_test.csv")

visits_raw = X_train.merge(y_train, on="Index").sort_values(["patient_id", "age"])
y      = visits_raw["target"].values
groups = visits_raw["patient_id"].values

visits_base = build_rich_features(visits_raw, target_col="target")
print(f"Base features: {visits_base.shape[1]}")

DROP = ["Index", "patient_id", "target"]
FAST_PARAMS = dict(
    max_iter=100, learning_rate=0.12,
    max_leaf_nodes=63, min_samples_leaf=20, random_state=0,
)

# %% Fit off imputer on all training data (for OOF and final submission)
off_imp_all = fit_off_imputer(visits_base)
visits_imp  = apply_off_imputer(visits_base, off_imp_all)
X_enc       = visits_imp.drop(columns=DROP, errors="ignore")
print(f"Features: {X_enc.shape[1]}")

# %% GroupKFold(3) OOF evaluation
kf = GroupKFold(n_splits=3)
cv_splits = list(kf.split(X_enc, y, groups=groups))

oof_preds = np.zeros(len(visits_base))
for tr, val in cv_splits:
    m = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**FAST_PARAMS))
    m.fit(X_enc.iloc[tr], y[tr])
    oof_preds[val] = m.predict(X_enc.iloc[val])
    print(f"  fold val RMSE={np.sqrt(((y[val] - oof_preds[val])**2).mean()):.4f}")

oof_rmse = np.sqrt(((y - oof_preds)**2).mean())
print(f"\nOOF RMSE (GroupKFold-3): {oof_rmse:.4f}")

# %% Comparison table
print(f"\n{'Model':<52} {'RMSE':>6}")
print("-" * 60)
print(f"{'12 + patient/rater encoding':52} {'?':>6}")
print(f"{'13 + two-stage off imputer (THIS)':52} {oof_rmse:>6.4f}")

# %% Push to Skore Hub
hub_model  = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**FAST_PARAMS))
hub_report = evaluate(hub_model, X_enc, y, splitter=cv_splits)  # honest OOF

cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("13_two_stage", hub_report)
print("Report pushed: 13_two_stage")

# %% Fit on ALL training data + Kaggle submission
final_model = make_pipeline(
    TableVectorizer(), HistGradientBoostingRegressor(**FAST_PARAMS)
)
final_model.fit(X_enc, y)

X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_feat     = build_rich_features(X_test_sorted, target_col=None)
test_feat     = apply_off_imputer(test_feat, off_imp_all)
X_test_final  = test_feat.drop(columns=DROP, errors="ignore")
for col in X_enc.columns:
    if col not in X_test_final.columns:
        X_test_final[col] = np.nan
X_test_final = X_test_final[X_enc.columns]

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission = X_test_sorted[["Index"]].copy()
submission["target"] = final_model.predict(X_test_final)
submission = submission.sort_values("Index")
submission.to_csv(submissions_dir / "13_two_stage.csv", index=False)
print(f"Submission: submissions/13_two_stage.csv ({len(submission)} rows)")
print(submission.head())
