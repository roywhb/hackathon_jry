# %% [markdown]
# # Experiment 14 — Stacked ensemble of three HGBR variants
#
# Three level-0 HGBR variants (different bias/variance trade-offs) trained on
# the exp13 feature set, combined via a Ridge meta-learner on OOF predictions.
#
# - Model A: moderate depth (100 trees, lr=0.12) — baseline
# - Model B: regularized (80 trees, l2=1.0) — lower variance
# - Model C: shallow (60 trees, max_leaf_nodes=31) — most regularized
#
# Fast settings: GroupKFold(3), all models complete in < 60s training.

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login
from skrub import TableVectorizer

from parkinson.features import build_rich_features
from parkinson.hub import load_skore_credentials

# %% Off imputer (same as exp13)
OFF_IMP_FEATS = [
    "on", "ledd", "disease_duration", "visit_rank", "age",
    "time_since_intake_on", "exp_mean_on", "exp_max_on", "exp_min_on",
    "prev_on", "drug_effect", "levo_conc_on", "sexM",
]


def fit_off_imputer(df_train):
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

# %% Three HGBR variants
params_A = dict(max_iter=100, learning_rate=0.12, max_leaf_nodes=63,  min_samples_leaf=20, random_state=0)
params_B = dict(max_iter=80,  learning_rate=0.12, max_leaf_nodes=63,  min_samples_leaf=30, random_state=1, l2_regularization=1.0)
params_C = dict(max_iter=60,  learning_rate=0.12, max_leaf_nodes=31,  min_samples_leaf=30, random_state=2)


def make_model(params):
    return make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**params))


# %% Apply off imputer globally
off_imp_all = fit_off_imputer(visits_base)
visits_imp  = apply_off_imputer(visits_base, off_imp_all)
X_enc       = visits_imp.drop(columns=DROP, errors="ignore")
print(f"Features: {X_enc.shape[1]}")

# %% OOF predictions for each level-0 model
kf = GroupKFold(n_splits=3)
cv_splits = list(kf.split(X_enc, y, groups=groups))

oof_A = np.zeros(len(visits_base))
oof_B = np.zeros(len(visits_base))
oof_C = np.zeros(len(visits_base))

for fold_i, (tr, val) in enumerate(cv_splits):
    X_tr  = X_enc.iloc[tr]
    X_val = X_enc.iloc[val]

    mA = make_model(params_A); mA.fit(X_tr, y[tr]); oof_A[val] = mA.predict(X_val)
    mB = make_model(params_B); mB.fit(X_tr, y[tr]); oof_B[val] = mB.predict(X_val)
    mC = make_model(params_C); mC.fit(X_tr, y[tr]); oof_C[val] = mC.predict(X_val)

    rA = np.sqrt(((y[val] - oof_A[val])**2).mean())
    rB = np.sqrt(((y[val] - oof_B[val])**2).mean())
    rC = np.sqrt(((y[val] - oof_C[val])**2).mean())
    print(f"  fold {fold_i}: A={rA:.4f}  B={rB:.4f}  C={rC:.4f}")

rmse_A = np.sqrt(((y - oof_A)**2).mean())
rmse_B = np.sqrt(((y - oof_B)**2).mean())
rmse_C = np.sqrt(((y - oof_C)**2).mean())
print(f"\nLevel-0 OOF:  A={rmse_A:.4f}  B={rmse_B:.4f}  C={rmse_C:.4f}")

# %% Ridge meta-learner
meta_X  = np.column_stack([oof_A, oof_B, oof_C])
meta_lr = Ridge(alpha=1.0, fit_intercept=True)
meta_lr.fit(meta_X, y)
stack_rmse = np.sqrt(((y - meta_lr.predict(meta_X))**2).mean())
avg_rmse   = np.sqrt(((y - meta_X.mean(axis=1))**2).mean())
print(f"Simple average RMSE:  {avg_rmse:.4f}")
print(f"Ridge meta RMSE:      {stack_rmse:.4f}")
print(f"Weights: A={meta_lr.coef_[0]:.3f}  B={meta_lr.coef_[1]:.3f}  C={meta_lr.coef_[2]:.3f}")

# %% Comparison table
print(f"\n{'Model':<52} {'RMSE':>6}")
print("-" * 60)
print(f"{'11 rich temporal':52} {'~2.25':>6}")
print(f"{'14 best solo':52} {min(rmse_A, rmse_B, rmse_C):>6.4f}")
print(f"{'14 Ridge meta-learner (THIS)':52} {stack_rmse:>6.4f}")

# %% Push to Skore Hub (model A)
hub_model  = make_model(params_A)
hub_report = evaluate(hub_model, X_enc, y, splitter=cv_splits)

cfg = load_skore_credentials()
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("14_ensemble_stack", hub_report)
print("Report pushed: 14_ensemble_stack")

# %% Fit final models on ALL training data
mA_final = make_model(params_A); mA_final.fit(X_enc, y)
mB_final = make_model(params_B); mB_final.fit(X_enc, y)
mC_final = make_model(params_C); mC_final.fit(X_enc, y)

X_test_sorted = X_test.sort_values(["patient_id", "age"]).copy()
test_feat     = build_rich_features(X_test_sorted, target_col=None)
test_feat     = apply_off_imputer(test_feat, off_imp_all)
X_test_final  = test_feat.drop(columns=DROP, errors="ignore")
for col in X_enc.columns:
    if col not in X_test_final.columns:
        X_test_final[col] = np.nan
X_test_final = X_test_final[X_enc.columns]

pA = mA_final.predict(X_test_final)
pB = mB_final.predict(X_test_final)
pC = mC_final.predict(X_test_final)
stack_test = meta_lr.predict(np.column_stack([pA, pB, pC]))

submissions_dir = Path("submissions")
submissions_dir.mkdir(exist_ok=True)
submission = X_test_sorted[["Index"]].copy()
submission["target"] = stack_test
submission = submission.sort_values("Index")
submission.to_csv(submissions_dir / "14_ensemble_stack.csv", index=False)
print(f"Submission: submissions/14_ensemble_stack.csv ({len(submission)} rows)")
print(submission.head())
