"""Diagnostic script: analyse residuals from exp 08, test trend features and neural net feasibility."""
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from skrub import TableVectorizer
import sys
sys.path.insert(0, 'src')
from parkinson.features import build_features

X = pd.read_csv('data/X_train.csv')
y = pd.read_csv('data/y_train.csv')
visits_raw = X.merge(y, on='Index').sort_values(['patient_id', 'age'])
visits = build_features(visits_raw)
y_arr  = visits['target'].values
groups = visits['patient_id'].values
DROP   = ['Index', 'patient_id', 'target']
X_full = visits.drop(columns=DROP, errors='ignore')

best_params = dict(max_iter=1000, learning_rate=0.02, max_leaf_nodes=127,
                   min_samples_leaf=10, random_state=0)
kf = GroupKFold(n_splits=5)
cv = list(kf.split(X_full, y_arr, groups))

# --- baseline OOF ---
oof = np.zeros(len(visits))
for tr, val in cv:
    m = make_pipeline(TableVectorizer(),
                      HistGradientBoostingRegressor(**best_params))
    m.fit(X_full.iloc[tr], y_arr[tr])
    oof[val] = m.predict(X_full.iloc[val])

df = visits.copy()
df['oof_pred'] = oof
df['abs_err']  = np.abs(y_arr - oof)
base_rmse = np.sqrt(((y_arr - oof)**2).mean())
print(f'Baseline RMSE (exp08): {base_rmse:.4f}')

# ==========================================================================
# 1. Per-patient linear trend features (expanding, NaN-safe)
# ==========================================================================
dd = visits['disease_duration'].fillna(0).values  # fallback 0 if age_at_diag missing

# For each patient, fit a slope on prior visits (target vs disease_duration)
trend_pred       = np.full(len(visits), np.nan)
patient_slope    = np.full(len(visits), np.nan)
patient_intercept = np.full(len(visits), np.nan)

pid_arr = visits['patient_id'].values
target_arr = y_arr.copy()

# Group indices by patient
from collections import defaultdict
pid_indices = defaultdict(list)
for i, pid in enumerate(pid_arr):
    pid_indices[pid].append(i)

for pid, idxs in pid_indices.items():
    idxs = sorted(idxs, key=lambda i: dd[i])   # sorted by disease_duration
    for j, i in enumerate(idxs):
        if j < 2:
            continue
        prior_x = dd[idxs[:j]].reshape(-1, 1)
        prior_y = target_arr[idxs[:j]]
        # drop NaN rows
        mask = np.isfinite(prior_x.ravel()) & np.isfinite(prior_y)
        if mask.sum() < 2:
            continue
        px, py = prior_x[mask], prior_y[mask]
        # manual OLS
        px_flat = px.ravel()
        slope = (np.cov(px_flat, py)[0,1]) / (np.var(px_flat) + 1e-10)
        intercept = py.mean() - slope * px_flat.mean()
        patient_slope[i]     = slope
        patient_intercept[i] = intercept
        trend_pred[i]        = slope * dd[i] + intercept

trend_mask = np.isfinite(trend_pred)
trend_rmse = np.sqrt(((target_arr[trend_mask] - trend_pred[trend_mask])**2).mean())
print(f'\nPure linear-trend RMSE (from prior visits, rows i>=2): {trend_rmse:.4f}')
print(f'HGBR RMSE (same rows): {np.sqrt(((target_arr[trend_mask] - oof[trend_mask])**2).mean()):.4f}')

print('\nBlending HGBR + per-patient linear trend:')
for w in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4]:
    bp = (1-w)*oof[trend_mask] + w*trend_pred[trend_mask]
    br = np.sqrt(((target_arr[trend_mask] - bp)**2).mean())
    print(f'  {int((1-w)*100)}/{int(w*100)} HGBR/trend  -> {br:.4f}')

# ==========================================================================
# 2. Add trend features as inputs to HGBR
# ==========================================================================
X_aug = X_full.copy()
X_aug['trend_pred']        = trend_pred      # NaN for first 2 visits — HGBR handles it
X_aug['patient_slope']     = patient_slope
X_aug['patient_intercept'] = patient_intercept

oof_aug = np.zeros(len(visits))
for tr, val in cv:
    m = make_pipeline(TableVectorizer(),
                      HistGradientBoostingRegressor(**best_params))
    m.fit(X_aug.iloc[tr], y_arr[tr])
    oof_aug[val] = m.predict(X_aug.iloc[val])
rmse_aug = np.sqrt(((y_arr - oof_aug)**2).mean())
print(f'\nHGBR + trend features as inputs: {rmse_aug:.4f}')

# ==========================================================================
# 3. Neural network feasibility check (MLP on numeric features)
# ==========================================================================
print('\n=== MLP feasibility (sklearn, 2 folds only for speed) ===')
NUM_COLS = [c for c in X_full.columns
            if X_full[c].dtype in [np.float64, np.float32, np.int64, np.int32, 'int8']
            and c not in ['off_missing', 'on_missing']]

X_num = X_full[NUM_COLS].fillna(X_full[NUM_COLS].median())

mlp_oof = np.zeros(len(visits))
cv2 = cv[:2]  # 2 folds only
for tr, val in cv2:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_num.iloc[tr])
    X_val_s = scaler.transform(X_num.iloc[val])
    mlp = MLPRegressor(hidden_layer_sizes=(256, 128, 64), activation='relu',
                       max_iter=300, early_stopping=True, random_state=0,
                       learning_rate_init=1e-3, batch_size=512)
    mlp.fit(X_tr_s, y_arr[tr])
    mlp_oof[val] = mlp.predict(X_val_s)

mask2 = mlp_oof != 0
mlp_rmse = np.sqrt(((y_arr[mask2] - mlp_oof[mask2])**2).mean())
hgbr_same = np.sqrt(((y_arr[mask2] - oof[mask2])**2).mean())
print(f'MLP RMSE (2 folds, numeric only): {mlp_rmse:.4f}')
print(f'HGBR RMSE (same 2 folds):         {hgbr_same:.4f}')
print()
print('=> MLP', 'BETTER' if mlp_rmse < hgbr_same else 'WORSE', 'than HGBR on this data')
