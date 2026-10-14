"""Leakage guards for the Bayesian curve regressor."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from parkinson.curve import BayesCurveRegressor

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def fitted():
    X = pd.read_csv(DATA / "X_train.csv")
    y = pd.read_csv(DATA / "y_train.csv")
    d = X.merge(y, on="Index")
    pids = d.patient_id.drop_duplicates().sample(400, random_state=0)
    tr = d[d.patient_id.isin(pids[:300])]
    te = d[d.patient_id.isin(pids[300:])]
    model = BayesCurveRegressor(
        gbm=HistGradientBoostingRegressor(max_iter=50, random_state=0),
        n_samples=300, n_comp=3, inner_folds=2,
    ).fit(tr.drop(columns=["Index", "target"]), tr.target.values)
    return model, te.drop(columns=["Index", "target"]).reset_index(drop=True)


def test_prediction_uses_only_own_patient_rows(fitted):
    """A patient's predictions must not depend on other test patients or row order."""
    model, Xte = fitted
    full = model.predict(Xte)
    one_pid = Xte.patient_id.iloc[0]
    alone = Xte[Xte.patient_id == one_pid]
    np.testing.assert_allclose(model.predict(alone), full[alone.index], rtol=1e-6)
    shuffled = Xte.sample(frac=1, random_state=1)
    np.testing.assert_allclose(model.predict(shuffled), full[shuffled.index.values], rtol=1e-6)


def test_no_target_column_needed(fitted):
    model, Xte = fitted
    assert "target" not in Xte.columns
    pred = model.predict(Xte)
    assert np.isfinite(pred).all() and (pred >= 0).all()
