"""Ablation script for exp10: test each improvement individually then combined.

Tests:
  1. Quadratic trend feature (needs >=3 prior visits)
  2. prev_trend_error (residual of linear trend at previous visit)
  3. Both combined
  4. Dedicated early model (visit_rank < 2) blended with late model
  5. All combined: quad + prev_trend_error + dedicated early model

Baseline: exp09 RMSE = 3.1976
"""
import sys, warnings
sys.path.insert(0, 'src')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skrub import TableVectorizer
from parkinson.features import build_features, add_patient_trend_features

# ── Load ────────────────────────────────────────────────────────────────────
X = pd.read_csv('data/X_train.csv')
y = pd.read_csv('data/y_train.csv')
visits_raw = X.merge(y, on='Index').sort_values(['patient_id', 'age'])
visits = build_features(visits_raw)
visits = add_patient_trend_features(visits, target_col='target')
y_arr  = visits['target'].values
groups = visits['patient_id'].values
DROP   = ['Index', 'patient_id', 'target']

bp_main  = dict(max_iter=1000, learning_rate=0.02, max_leaf_nodes=127, min_samples_leaf=10, random_state=0)
bp_early = dict(max_iter=2000, learning_rate=0.01, max_leaf_nodes=63,  min_samples_leaf=5,  random_state=0)
kf = GroupKFold(n_splits=5)


def oof_rmse_full(X_df, y, grp, pipeline):
    cv = list(kf.split(X_df, y, grp))
    preds = np.zeros(len(y))
    for tr, val in cv:
        m = clone(pipeline)
        m.fit(X_df.iloc[tr], y[tr])
        preds[val] = m.predict(X_df.iloc[val])
    return np.sqrt(((y - preds)**2).mean()), preds, cv


def add_quadratic_trend(df, target_col='target'):
    """Per-patient quadratic OLS on prior visits (needs >=3)."""
    df = df.copy()
    n = len(df)
    quad_pred = np.full(n, np.nan)
    dd      = df['disease_duration'].fillna(0).values
    targets = df[target_col].values if (target_col and target_col in df.columns) else None
    pids    = df['patient_id'].values
    if targets is None:
        df['quad_pred'] = np.nan
        return df
    pid_idx = defaultdict(list)
    for i, pid in enumerate(pids):
        pid_idx[pid].append(i)
    for pid, idxs in pid_idx.items():
        idxs_s = sorted(idxs, key=lambda i: dd[i])
        for j, i in enumerate(idxs_s):
            if j < 3:
                continue
            px = dd[idxs_s[:j]]
            py = targets[idxs_s[:j]]
            valid = np.isfinite(px) & np.isfinite(py)
            if valid.sum() < 3:
                continue
            try:
                coeffs = np.polyfit(px[valid], py[valid], 2)
                quad_pred[i] = np.polyval(coeffs, dd[i])
            except Exception:
                pass
    df['quad_pred'] = quad_pred
    return df


def add_trend_residual(df, target_col='target'):
    """Previous visit's (target - trend_pred) as a feature."""
    df = df.copy()
    if target_col not in df.columns or 'trend_pred' not in df.columns:
        df['prev_trend_error'] = np.nan
        return df
    df['_te'] = df[target_col] - df['trend_pred']
    df['prev_trend_error'] = df.groupby('patient_id')['_te'].shift(1)
    df.drop(columns=['_te'], inplace=True)
    return df


model_main = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**bp_main))

print('=' * 58)
print('EXP10 ABLATION')
print('=' * 58)

# ── Baseline (exp09) ────────────────────────────────────────────────────────
X_base = visits.drop(columns=DROP, errors='ignore')
rmse_base, oof_base, cv_base = oof_rmse_full(X_base, y_arr, groups, model_main)
print(f'Baseline exp09                     : {rmse_base:.4f}')

# ── Test 1: quadratic trend ─────────────────────────────────────────────────
v1 = add_quadratic_trend(visits, 'target')
rmse_1, oof_1, _ = oof_rmse_full(v1.drop(columns=DROP, errors='ignore'), y_arr, groups, model_main)
print(f'+ quad_pred                        : {rmse_1:.4f}  ({rmse_1-rmse_base:+.4f})')

# ── Test 2: prev_trend_error ────────────────────────────────────────────────
v2 = add_trend_residual(visits, 'target')
rmse_2, oof_2, _ = oof_rmse_full(v2.drop(columns=DROP, errors='ignore'), y_arr, groups, model_main)
print(f'+ prev_trend_error                 : {rmse_2:.4f}  ({rmse_2-rmse_base:+.4f})')

# ── Test 3: both ────────────────────────────────────────────────────────────
v3 = add_quadratic_trend(visits, 'target')
v3 = add_trend_residual(v3, 'target')
rmse_3, oof_3, _ = oof_rmse_full(v3.drop(columns=DROP, errors='ignore'), y_arr, groups, model_main)
print(f'+ quad + prev_trend_error          : {rmse_3:.4f}  ({rmse_3-rmse_base:+.4f})')

# ── Test 4: dedicated early model (visit_rank < 2) ──────────────────────────
# Use best feature set found so far (test3 = quad + prev_trend_error)
X3 = v3.drop(columns=DROP, errors='ignore')
vr = visits['visit_rank'].values
mask_early = vr < 2
mask_late  = vr >= 2

X_early = X3[mask_early];  y_early = y_arr[mask_early];  grp_early = groups[mask_early]
X_late  = X3[mask_late];   y_late  = y_arr[mask_late];   grp_late  = groups[mask_late]

model_e = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**bp_early))
model_l = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**bp_main))

cv_e = list(kf.split(X_early, y_early, grp_early))
oof_e = np.zeros(len(y_early))
for tr, val in cv_e:
    m = clone(model_e); m.fit(X_early.iloc[tr], y_early[tr]); oof_e[val] = m.predict(X_early.iloc[val])

cv_l = list(kf.split(X_late, y_late, grp_late))
oof_l = np.zeros(len(y_late))
for tr, val in cv_l:
    m = clone(model_l); m.fit(X_late.iloc[tr], y_late[tr]); oof_l[val] = m.predict(X_late.iloc[val])

oof_split = np.zeros(len(y_arr))
oof_split[mask_early] = oof_e
oof_split[mask_late]  = oof_l
rmse_split = np.sqrt(((y_arr - oof_split)**2).mean())
rmse_e_only = np.sqrt(((y_early - oof_e)**2).mean())
rmse_l_only = np.sqrt(((y_late  - oof_l)**2).mean())
print(f'Dedicated early+late (quad+pte)    : {rmse_split:.4f}  ({rmse_split-rmse_base:+.4f})')
print(f'  early segment (visit<2)  RMSE    : {rmse_e_only:.4f}')
print(f'  late  segment (visit>=2) RMSE    : {rmse_l_only:.4f}')

# ── Summary ─────────────────────────────────────────────────────────────────
print()
print(f'Best so far: {min(rmse_base, rmse_1, rmse_2, rmse_3, rmse_split):.4f}')
