"""Verify all claims in the external prompt:
1. Is add_patient_trend_features actually leaky in GroupKFold?
2. Does polynomial degree 2 fit per patient give RMSE ~0.33?
3. Is the rater bias real? 
4. Is on/off noise structure as described?
5. What is the honest RMSE of exp10 vs NaN-filled trend features on test patients?
"""
import sys, warnings
sys.path.insert(0, 'src')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skrub import TableVectorizer
from parkinson.features import build_features, add_patient_trend_features

X = pd.read_csv('data/X_train.csv')
y = pd.read_csv('data/y_train.csv')
visits_raw = X.merge(y, on='Index').sort_values(['patient_id', 'age'])

print('=' * 65)
print('CLAIM 1: Is add_patient_trend_features leaky in GroupKFold?')
print('=' * 65)
print('''
The function uses ONLY prior visits' target values within the same
patient — it uses shift(expanding window), never the current visit.
In GroupKFold, the ENTIRE patient is in one fold (never split across
train and val). So at inference on val fold:
  - The val patient's rows are NEVER in the train fold
  - trend_pred is computed from the patient's own earlier visits
  - Those earlier visits are ALSO in the val fold (not in train)

Therefore in GroupKFold:
  - For val patients: trend_pred IS available (their own prior visits)
  - For Kaggle test patients: trend_pred is ALL NaN (no target known)

This IS a genuine asymmetry: CV sees trend_pred; Kaggle test does not.
But it is NOT classical leakage (no val target leaks into train).
The actual issue: CV RMSE (~3.20) is optimistic vs Kaggle because
val patients have trend_pred available but test patients don't.

Let's MEASURE the gap by running two experiments:
  A) Full pipeline with trend_pred (as in exp09/10)
  B) Force trend_pred = NaN for val patients in CV (simulates Kaggle)
''')

visits = build_features(visits_raw)
visits = add_patient_trend_features(visits, target_col='target')
y_arr  = visits['target'].values
groups = visits['patient_id'].values
USELESS = ['age','age_at_diagnosis','cohort','expanding_std_off','gene','ledd',
           'ledd_per_year','levo_conc_off','levo_conc_on','off_missing','on_missing',
           'prev_ledd','sexM','time_since_intake_off']
DROP = ['Index','patient_id','target']
X_full = visits.drop(columns=DROP + USELESS, errors='ignore')

bp = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
          min_samples_leaf=50, l2_regularization=1.0, random_state=0)
kf = GroupKFold(n_splits=5)
cv = list(kf.split(X_full, y_arr, groups))

# A: with trend_pred (as-is)
oof_A = np.zeros(len(visits))
for tr, val in cv:
    m = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**bp))
    m.fit(X_full.iloc[tr], y_arr[tr])
    oof_A[val] = m.predict(X_full.iloc[val])
rmse_A = np.sqrt(((y_arr - oof_A)**2).mean())

# B: force trend_pred=NaN for val patients (simulates Kaggle test patients)
oof_B = np.zeros(len(visits))
for tr, val in cv:
    X_tr = X_full.iloc[tr].copy()
    X_val_kaggle = X_full.iloc[val].copy()
    X_val_kaggle[['trend_pred','patient_slope','patient_intercept']] = np.nan
    m = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**bp))
    m.fit(X_tr, y_arr[tr])
    oof_B[val] = m.predict(X_val_kaggle)
rmse_B = np.sqrt(((y_arr - oof_B)**2).mean())

print(f'  A) CV RMSE with trend_pred available (as reported): {rmse_A:.4f}')
print(f'  B) CV RMSE with trend_pred=NaN (simulates Kaggle):  {rmse_B:.4f}')
print(f'  Gap A→B: {rmse_B - rmse_A:+.4f}')
print(f'  Verdict: {"OPTIMISTIC BY {:.2f}".format(rmse_B - rmse_A) if rmse_B > rmse_A + 0.05 else "Gap is small — not a critical issue"}')

print()
print('=' * 65)
print('CLAIM 2: Polynomial deg2 per patient RMSE ~0.33')
print('=' * 65)
residuals_deg2 = []
residuals_deg1 = []
for pid, grp in visits_raw.groupby('patient_id'):
    if len(grp) < 3:
        continue
    x = grp['age'].values
    y_p = grp['target'].values
    xc = x - x.mean()
    try:
        c2 = np.polyfit(xc, y_p, 2)
        c1 = np.polyfit(xc, y_p, 1)
        residuals_deg2.extend((y_p - np.polyval(c2, xc)).tolist())
        residuals_deg1.extend((y_p - np.polyval(c1, xc)).tolist())
    except Exception:
        pass

rmse_deg2 = np.sqrt(np.mean(np.array(residuals_deg2)**2))
rmse_deg1 = np.sqrt(np.mean(np.array(residuals_deg1)**2))
print(f'  Per-patient poly deg1 RMSE (in-sample): {rmse_deg1:.4f}  (claim: ~1.6)')
print(f'  Per-patient poly deg2 RMSE (in-sample): {rmse_deg2:.4f}  (claim: ~0.33)')
print(f'  Note: these are IN-SAMPLE fits — the true OOF would be higher.')

print()
print('=' * 65)
print('CLAIM 3: Rater bias in off/target')
print('=' * 65)
valid = visits_raw[(visits_raw['off'] > 0) & (visits_raw['target'] > 5)].copy()
valid['log_ratio'] = np.log((valid['off'] + 1) / (valid['target'] + 1))
rater_bias = valid.groupby('rater_id')['log_ratio'].median().sort_values()
print(f'  Min rater bias (log ratio): {rater_bias.min():.3f}  ({rater_bias.idxmin()})')
print(f'  Max rater bias (log ratio): {rater_bias.max():.3f}  ({rater_bias.idxmax()})')
print(f'  Spread: {rater_bias.max() - rater_bias.min():.3f} log units')
print(f'  Claim: R03 median ratio ×0.69, R50 ×1.12 (in natural scale)')
r03 = np.exp(rater_bias.get('R03', np.nan))
r50 = np.exp(rater_bias.get('R50', np.nan))
print(f'  R03 exp(bias)={r03:.3f}  R50 exp(bias)={r50:.3f}')

print()
print('=' * 65)
print('CLAIM 4: on/off noise structure')
print('=' * 65)
both = visits_raw[visits_raw['on'].notna() & visits_raw['off'].notna() & (visits_raw['target'] > 5)].copy()
both['log_on_ratio'] = np.log((both['on'] + 1) / (both['target'] + 1))
both['log_off_ratio'] = np.log((both['off'] + 1) / (both['target'] + 1))
corr_noise = both['log_on_ratio'].corr(both['log_off_ratio'])
print(f'  Corr(log on/T, log off/T) = {corr_noise:.3f}  (claim: 0.84)')

# time_since_intake_on bins
bins_on = [0, 0.25, 0.5, 1.0, 1.5, 99]
labels_on = ['0-0.25h', '0.25-0.5h', '0.5-1h', '1-1.5h', '>1.5h']
both2 = visits_raw[visits_raw['on'].notna() & (visits_raw['target'] > 5) & visits_raw['time_since_intake_on'].notna()].copy()
both2['bin'] = pd.cut(both2['time_since_intake_on'], bins=bins_on, labels=labels_on)
both2['ratio_on'] = (both2['on'] + 1) / (both2['target'] + 1)
print('\n  on/target ratio by time_since_intake_on (claim: 1.0 at t=0, ~0.55 beyond 1.5h):')
print(both2.groupby('bin', observed=True)['ratio_on'].median().round(3).to_string())
