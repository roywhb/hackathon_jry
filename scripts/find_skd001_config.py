"""Find the config that passes SKD001 with best test RMSE.

Strategy:
  1. Drop the 14 useless features identified by SKD012
  2. Grid-search regularization (l2, min_samples_leaf, max_leaf_nodes, max_iter)
  3. For each config: compute train/test gap AND check if SKD001 passes
  4. Pick the config with lowest test RMSE that passes SKD001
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
from skore import evaluate

# ── Load ────────────────────────────────────────────────────────────────────
X = pd.read_csv('data/X_train.csv')
y = pd.read_csv('data/y_train.csv')
visits_raw = X.merge(y, on='Index').sort_values(['patient_id', 'age'])
visits = build_features(visits_raw)
visits = add_patient_trend_features(visits, target_col='target')
y_arr  = visits['target'].values
groups = visits['patient_id'].values
DROP   = ['Index', 'patient_id', 'target']

# Features identified as useless by SKD012
USELESS = [
    'age', 'age_at_diagnosis', 'cohort', 'expanding_std_off', 'gene', 'ledd',
    'ledd_per_year', 'levo_conc_off', 'levo_conc_on', 'off_missing', 'on_missing',
    'prev_ledd', 'sexM', 'time_since_intake_off',
]
X_full = visits.drop(columns=DROP, errors='ignore')
X_trim = X_full.drop(columns=USELESS, errors='ignore')
print(f'Features: {X_full.shape[1]} full -> {X_trim.shape[1]} trimmed')
print('Kept:', X_trim.columns.tolist())

kf = GroupKFold(n_splits=5)
cv = list(kf.split(X_trim, y_arr, groups))


def check_skd001(report) -> bool:
    """Return True if SKD001 (overfitting) does NOT appear as an issue."""
    chk_str = str(report.checks)
    # SKD001 is an issue if it appears after "Issues:" in the summary
    lines = chk_str.split('\n')
    in_issues = False
    for line in lines:
        if line.strip().startswith('Issues:'):
            in_issues = True
            continue
        if line.strip().startswith('Passed:') or line.strip().startswith('Tips:'):
            in_issues = False
        if in_issues and 'SKD001' in line:
            return False  # SKD001 is an issue
    return True


def get_train_test_gap(report) -> tuple:
    """Return (mean_train_rmse, mean_test_rmse) across folds."""
    train_rmses, test_rmses = [], []
    for r in report.reports_:
        tr = float(r.metrics.rmse(data_source='train'))
        te = float(r.metrics.rmse(data_source='test'))
        train_rmses.append(tr)
        test_rmses.append(te)
    return np.mean(train_rmses), np.mean(test_rmses)


# ── Grid search ─────────────────────────────────────────────────────────────
configs = [
    dict(max_iter=200, learning_rate=0.1,  max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,  random_state=0),
    dict(max_iter=200, learning_rate=0.1,  max_leaf_nodes=15, min_samples_leaf=80,  l2_regularization=1.0,  random_state=0),
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,  l2_regularization=1.0,  random_state=0),
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60,  l2_regularization=1.0,  random_state=0),
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,  l2_regularization=2.0,  random_state=0),
    dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,  l2_regularization=1.0,  random_state=0),
    dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50,  l2_regularization=2.0,  random_state=0),
    dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=30,  l2_regularization=1.0,  random_state=0),
    dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=30,  l2_regularization=2.0,  random_state=0),
]

print()
print(f"{'Config':<55} {'train':>6} {'test':>6} {'gap':>7} {'ratio':>6} {'SKD001':>8}")
print('-' * 92)

results = []
for cfg in configs:
    model = make_pipeline(TableVectorizer(), HistGradientBoostingRegressor(**cfg))
    report = evaluate(model, X_trim, y_arr, splitter=cv)
    train_rmse, test_rmse = get_train_test_gap(report)
    gap   = test_rmse - train_rmse
    ratio = test_rmse / train_rmse
    skd001_ok = check_skd001(report)
    label = f"iter={cfg['max_iter']},lr={cfg['learning_rate']},lv={cfg['max_leaf_nodes']},ms={cfg['min_samples_leaf']},l2={cfg['l2_regularization']}"
    print(f'{label:<55} {train_rmse:>6.3f} {test_rmse:>6.3f} {gap:>7.3f} {ratio:>6.2f}x {"PASS" if skd001_ok else "FAIL":>8}')
    results.append((test_rmse, skd001_ok, cfg, train_rmse))

# ── Best passing config ──────────────────────────────────────────────────────
passing = [(rmse, cfg, tr) for rmse, ok, cfg, tr in results if ok]
print()
if passing:
    best_test, best_cfg, best_train = min(passing, key=lambda x: x[0])
    print(f'Best passing config: test_RMSE={best_test:.4f}  train_RMSE={best_train:.4f}')
    print(f'Config: {best_cfg}')
else:
    print('No config passed SKD001 — need more regularization')
    # Show the closest (smallest ratio)
    best_ratio = min(results, key=lambda r: r[0]/1 if r[1] else (r[3] > 0 and r[0]/r[3]))
    print(f'Closest: ratio={results[-1][0]/results[-1][3]:.2f}x  test={results[-1][0]:.4f}')
