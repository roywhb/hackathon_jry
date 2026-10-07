"""Full EDA audit + preprocessing impact on RMSE.

Tests in order:
  1. Duplicates
  2. Outlier detection (IQR 3x) + impact of removing them
  3. Target distribution (skewness, kurtosis)
  4. Target transformation: identity vs log1p vs sqrt
  5. Imputation (median) vs NaN-signal for HGBR
  6. Ordinal/manual encoding of categoricals vs TableVectorizer

Baseline: exp09 pipeline (build_features + trend features + TableVectorizer + HGBR tuned).
Each test uses GroupKFold(5) on patient groups — same as Kaggle.
"""
import sys
sys.path.insert(0, 'src')

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skrub import TableVectorizer

from parkinson.features import build_features, add_patient_trend_features

# ── Load ────────────────────────────────────────────────────────────────────
X_raw = pd.read_csv('data/X_train.csv')
y_raw = pd.read_csv('data/y_train.csv')
visits_raw = X_raw.merge(y_raw, on='Index').sort_values(['patient_id', 'age'])

# ── Build features (exp09 stack) ────────────────────────────────────────────
visits = build_features(visits_raw)
visits = add_patient_trend_features(visits, target_col='target')
y_arr   = visits['target'].values
groups  = visits['patient_id'].values
DROP    = ['Index', 'patient_id', 'target']
X_full  = visits.drop(columns=DROP, errors='ignore')

best_params = dict(max_iter=1000, learning_rate=0.02, max_leaf_nodes=127,
                   min_samples_leaf=10, random_state=0)
kf = GroupKFold(n_splits=5)
cv = list(kf.split(X_full, y_arr, groups))


def oof_rmse(X, y, pipeline, cv_splits):
    preds = np.zeros(len(y))
    for tr, val in cv_splits:
        m = clone(pipeline)
        m.fit(X.iloc[tr], y[tr])
        preds[val] = m.predict(X.iloc[val])
    return np.sqrt(((y - preds) ** 2).mean())


baseline_model = make_pipeline(TableVectorizer(),
                                HistGradientBoostingRegressor(**best_params))

print('=' * 60)
print('EDA AUDIT — preprocessing impact on RMSE')
print('Baseline = exp09 (trend features + HGBR tuned)')
print('=' * 60)

# ── 1. DUPLICATES ───────────────────────────────────────────────────────────
print('\n--- 1. DUPLICATES ---')
n_dup_rows  = visits_raw.duplicated().sum()
n_dup_index = visits_raw['Index'].duplicated().sum()
print(f'  Duplicate rows  : {n_dup_rows}')
print(f'  Duplicate Index : {n_dup_index}')
print('  => No action needed' if n_dup_rows == 0 else '  => DUPLICATES FOUND — investigate')

# ── 2. OUTLIER ANALYSIS ─────────────────────────────────────────────────────
print('\n── 2. OUTLIERS (IQR x3) ──')
raw_num = ['age', 'age_at_diagnosis', 'ledd',
           'time_since_intake_on', 'time_since_intake_off',
           'on', 'off', 'target']
outlier_mask = pd.Series(False, index=visits_raw.index)
for c in raw_num:
    q1, q3 = visits_raw[c].quantile(0.25), visits_raw[c].quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
    col_mask = (visits_raw[c] < lo) | (visits_raw[c] > hi)
    n_out = col_mask.sum()
    print(f'  {c:<30} range=[{visits_raw[c].min():.1f},{visits_raw[c].max():.1f}]  outliers={n_out}')
    outlier_mask |= col_mask.fillna(False)

print(f'\n  Total rows with at least one outlier: {outlier_mask.sum()} / {len(visits_raw)}')
print(f'  ({outlier_mask.mean()*100:.1f}% of data)')

# RMSE with outlier rows removed
idx_keep = visits.index[~outlier_mask.values]
mask_arr  = ~outlier_mask.values
X_no_out  = X_full[mask_arr]
y_no_out  = y_arr[mask_arr]
grp_no_out = groups[mask_arr]
cv_no_out  = list(kf.split(X_no_out, y_no_out, grp_no_out))
rmse_no_out = oof_rmse(X_no_out, y_no_out, baseline_model, cv_no_out)
rmse_base   = oof_rmse(X_full, y_arr, baseline_model, cv)
print(f'\n  RMSE baseline (all data)      : {rmse_base:.4f}')
print(f'  RMSE without outlier rows     : {rmse_no_out:.4f}')
print(f'  => Removing outliers {"HELPS" if rmse_no_out < rmse_base else "HURTS or is neutral"} ({rmse_no_out - rmse_base:+.4f})')

# ── 3. TARGET DISTRIBUTION ──────────────────────────────────────────────────
print('\n── 3. TARGET DISTRIBUTION ──')
print(pd.Series(y_arr).describe().round(2).to_string())
print(f'  Skewness : {stats.skew(y_arr):.3f}')
print(f'  Kurtosis : {stats.kurtosis(y_arr):.3f}')
_, p_norm = stats.normaltest(y_arr)
print(f'  Normality test p-value : {p_norm:.2e}  {"=> NOT normal" if p_norm < 0.05 else "=> normal"}')

# ── 4. TARGET TRANSFORMATION ────────────────────────────────────────────────
print('\n── 4. TARGET TRANSFORMATIONS ──')
transforms = {
    'identity (baseline)': (lambda y: y,        lambda p: p),
    'log1p / expm1':       (np.log1p,            np.expm1),
    'sqrt / square':       (np.sqrt,             np.square),
}
for name, (fwd, inv) in transforms.items():
    y_t = fwd(y_arr)
    preds_t = np.zeros(len(y_t))
    for tr, val in cv:
        m = clone(baseline_model)
        m.fit(X_full.iloc[tr], y_t[tr])
        preds_t[val] = m.predict(X_full.iloc[val])
    preds_orig = inv(preds_t)
    rmse_t = np.sqrt(((y_arr - preds_orig) ** 2).mean())
    marker = ' ← BETTER' if rmse_t < rmse_base - 0.01 else (' ← WORSE' if rmse_t > rmse_base + 0.01 else ' ← same')
    print(f'  {name:<30}: RMSE = {rmse_t:.4f}{marker}')

# ── 5. IMPUTATION vs NaN-SIGNAL ─────────────────────────────────────────────
print('\n── 5. IMPUTATION vs NaN-AS-SIGNAL ──')
# Median imputation on numeric cols before HGBR
impute_model = make_pipeline(
    TableVectorizer(),
    SimpleImputer(strategy='median'),
    HistGradientBoostingRegressor(**best_params),
)
rmse_imputed = oof_rmse(X_full, y_arr, impute_model, cv)
print(f'  RMSE with median imputation   : {rmse_imputed:.4f}')
print(f'  RMSE NaN as signal (baseline) : {rmse_base:.4f}')
print(f'  => NaN-signal {"BETTER" if rmse_base < rmse_imputed else "worse"} by {abs(rmse_imputed - rmse_base):.4f}')

# ── 6. MANUAL CATEGORICAL ENCODING vs TableVectorizer ──────────────────────
print('\n── 6. CATEGORICAL ENCODING COMPARISON ──')
# Manual: one-hot for cohort/gene, label encode rater_id
visits_manual = visits.copy()
for c in ['cohort', 'gene']:
    dummies = pd.get_dummies(visits_manual[c], prefix=c, dummy_na=True).astype('int8')
    visits_manual = pd.concat([visits_manual, dummies], axis=1)
# rater_id: frequency encoding
freq = visits_manual['rater_id'].value_counts(normalize=True)
visits_manual['rater_freq'] = visits_manual['rater_id'].map(freq).fillna(0)
X_manual = visits_manual.drop(
    columns=DROP + ['cohort', 'gene', 'rater_id'], errors='ignore'
).select_dtypes(include='number')
cv_manual = list(kf.split(X_manual, y_arr, groups))
hgbr_only = HistGradientBoostingRegressor(**best_params)
rmse_manual = oof_rmse(X_manual, y_arr, hgbr_only, cv_manual)
print(f'  RMSE manual encoding (OHE+freq): {rmse_manual:.4f}')
print(f'  RMSE TableVectorizer (baseline): {rmse_base:.4f}')
print(f'  => TableVectorizer {"BETTER" if rmse_base < rmse_manual else "worse"} by {abs(rmse_manual - rmse_base):.4f}')

# ── SUMMARY ─────────────────────────────────────────────────────────────────
print('\n' + '=' * 60)
print('SUMMARY')
print('=' * 60)
print(f'  Baseline RMSE (exp09)             : {rmse_base:.4f}')
print(f'  After removing outliers           : {rmse_no_out:.4f}  ({rmse_no_out-rmse_base:+.4f})')
print(f'  With log1p target transform       : (see above)')
print(f'  With median imputation            : {rmse_imputed:.4f}  ({rmse_imputed-rmse_base:+.4f})')
print(f'  With manual OHE+freq encoding     : {rmse_manual:.4f}  ({rmse_manual-rmse_base:+.4f})')
