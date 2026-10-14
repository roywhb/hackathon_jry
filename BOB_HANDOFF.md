# Mission pour Bob : tester le modèle « Bayesian patient curve » (exp 11)

## Contexte en bref
- Tâche : prédire `target` (score MDS-UPDRS « true OFF ») pour chaque visite ; split Kaggle **par patient**.
- **Les anciennes exp 09/10 (RMSE 3.21) fuient** : `add_patient_trend_features` régresse le `target`
  des visites précédentes. En GroupKFold, les patients de validation reçoivent leurs propres cibles ;
  sur Kaggle ces features valent NaN. Ne pas les réutiliser.
- Nouveau modèle, sans fuite : il n'utilise que les colonnes X de toutes les visites d'un même patient
  (X_test contient toutes les visites des patients test). Tout ce qui lit `target` est appris dans `fit`.
- Résultat obtenu de mon côté : **RMSE 3.289 ± 0.14** (skore, GroupKFold-5 par patient).
  Ratio test/train ≈ 1.21. Durée : ~4 min de fit par fold.

## Étapes à suivre
1. Crée les deux fichiers ci-dessous **exactement** (chemins relatifs à la racine du repo) :
   - `src/parkinson/curve.py`
   - `experiments/11_bayes_curve.py`
   - (optionnel) `tests/test_curve.py`
2. Lance les tests de non-fuite (≈10 s) :
   `PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests/test_curve.py -q`
   (PowerShell : `$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m pytest tests/test_curve.py -q`)
3. Lance l'expérience (≈20–25 min, 5 folds en parallèle puis le fit final) :
   `PYTHONPATH=src .venv/Scripts/python.exe experiments/11_bayes_curve.py`
   Pour pousser le rapport sur Skore Hub, définis `PUSH_HUB=1` avant de lancer.
4. Vérifie et rapporte :
   - RMSE test moyen (attendu ≈ 3.29) et RMSE train ; ratio test/train ≤ ~1.2 ;
   - le contenu de `report.checks`, surtout SKD001 (overfitting) et SKD002 (underfitting) ;
   - que `submissions/11_bayes_curve.csv` existe : en-tête `Index,target`, 11 013 lignes, aucune valeur NaN ou négative.
5. Si SKD001 échoue : régularise davantage le HGBR (`max_leaf_nodes=11`, `min_samples_leaf=200`)
   ou monte `smooth` à 0.8, puis relance. Ne réintroduis **jamais** de feature calculée à partir de `target`.

## Rappels anti-triche
- Pas de `patient_id` ni d'`Index` comme feature. `patient_id` sert seulement à grouper les visites.
- La prédiction d'un patient ne doit dépendre que de ses propres lignes X ; `tests/test_curve.py` le vérifie.
- Si tu obtiens un RMSE < 2.5, cherche d'abord une fuite.

---

## Fichier 1 : `src/parkinson/curve.py`

```python
"""Bayesian patient-curve model for the true-OFF target (leak-free).

Why this works
--------------
EDA findings (see CLAUDE_CONTEXT.md, section "Exp 11"):

* The target is a smooth, almost quadratic curve of age per patient
  (in-sample quadratic fit RMSE 0.33).
* ``off`` and ``on`` are noisy *multiplicative* measurements of that curve:
  ``off ~ T * rater_bias * V`` and ``on ~ off * R(time_since_intake_on)``.
  The rater bias ranges from x0.69 to x1.12; the per-visit factor ``V`` is
  shared by ``on`` and ``off`` (corr 0.84), strongly left-skewed with a
  sharp upper edge, and independent across visits.
* ``on`` also carries a per-patient drug-response offset, estimable from the
  visits where both scores were taken.

So the target of a visit is best estimated from **all the visits of the same
patient** (their X columns only — never their targets), by:

1. ``Calibrator`` — rater / intake-time corrections, learned on training rows.
2. ``CurvePosterior`` — per-patient Bayesian posterior over a quadratic curve,
   with a conditional Gaussian-mixture prior p(curve | patient covariates) and
   *learned* non-Gaussian noise densities p(log meas - log T | T level).
   Posterior mean is computed by adaptive importance sampling.
3. ``BayesCurveRegressor`` — a regularised HistGradientBoosting model on the
   residual ``target - posterior_mean`` using posterior summaries and robust
   per-patient statistics. Training-row posterior features are cross-fitted
   (GroupKFold over patients) so the booster sees the same feature
   distribution at fit and predict time.

Everything that touches the target is learned inside ``fit`` — wrap the
estimator in ``skore.evaluate`` with patient-grouped splits and every fold is
honest. Test-time features use only ``X_test`` rows.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import gaussian_kde
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold

EPS = 1.0
TI_BINS = [-np.inf, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, np.inf]
TIO_BINS = [-np.inf, 9, 10, 11, 12, 13, 14, 16, 18, np.inf]
CATS = ["cohort", "gene", "rater_id"]
BASE = ["sexM", "age_at_diagnosis", "age", "ledd", "time_since_intake_on",
        "time_since_intake_off", "on", "off", "cohort", "gene", "rater_id"]
G0, G1, NG = -4.5, 1.5, 1201
GRID = np.linspace(G0, G1, NG)
DG = GRID[1] - GRID[0]


# ── 1. Measurement calibration ─────────────────────────────────────────────


def _bin(x, bins):
    b = np.digitize(x, bins[1:-1])
    return np.where(np.isnan(x), -1, b)


class Calibrator:
    """Multiplicative rater and intake-time biases (log scale)."""

    def fit(self, df):
        t = df[df.target > 5]
        ro = np.log((t.off + EPS) / (t.target + EPS))
        rn = np.log((t.on + EPS) / (t.target + EPS))
        clean = t.off.notna() & ~(t.time_since_intake_off < 12)
        self.glob_ = np.nanmedian(ro[clean])
        self.rater_ = (ro[clean] - self.glob_).groupby(t.rater_id[clean], observed=True).median().to_dict()
        rat = t.rater_id.map(self.rater_).astype(float).fillna(0).values
        has_off, has_on = t.off.notna().values, t.on.notna().values
        bo = _bin(t.time_since_intake_off.values, TIO_BINS)
        s = pd.Series(ro.values - rat - self.glob_)[has_off]
        self.koff_ = s.groupby(bo[has_off]).median().to_dict()
        bn = _bin(t.time_since_intake_on.values, TI_BINS)
        s = pd.Series(rn.values - rat - self.glob_)[has_on]
        self.kon_ = s.groupby(bn[has_on]).median().to_dict()
        return self

    def z(self, df):
        """Calibrated log-measurements (estimates of log(T + 1)) for off and on."""
        rat = df.rater_id.map(self.rater_).astype(float).fillna(0).values
        ko = np.array([self.koff_.get(b, 0.0) for b in _bin(df.time_since_intake_off.values, TIO_BINS)])
        kn = np.array([self.kon_.get(b, 0.0) for b in _bin(df.time_since_intake_on.values, TI_BINS)])
        zo = np.log(df.off.values + EPS) - self.glob_ - rat - ko
        zn = np.log(df.on.values + EPS) - self.glob_ - rat - kn
        return zo, zn


def _on_response(df, zo, zn, k=1.0):
    """Per-patient on-vs-off drug-response offset, shrunk toward 0 (X only)."""
    both = np.isfinite(zo) & np.isfinite(zn)
    g = pd.Series(np.where(both, zn - zo, np.nan)).groupby(df.patient_id.values)
    med, nb = g.transform("median").values, g.transform("count").values
    return np.nan_to_num(np.where(nb > 0, med * nb / (nb + k), 0.0))


# ── 2. Bayesian per-patient curve posterior ───────────────────────────────


class CondDensity:
    """log p(u | log T): KDE per log-T bin, linearly interpolated between bins."""

    def __init__(self, nbins=6, bw=0.05, floor=0.01):
        self.nbins, self.bw, self.floor = nbins, bw, floor

    def _kde(self, u):
        u = np.clip(u, G0, G1)
        kd = gaussian_kde(u, bw_method=self.bw)(GRID)
        return np.log((1 - self.floor) * kd + self.floor / (G1 - G0))

    def fit(self, u, lt):
        ok = np.isfinite(u) & np.isfinite(lt)
        u, lt = u[ok], lt[ok]
        q = np.quantile(lt, np.linspace(0, 1, self.nbins + 1))
        sel = [(lt >= q[i]) & (lt <= q[i + 1]) for i in range(self.nbins)]
        self.centres_ = np.array([np.median(lt[s]) for s in sel])
        self.tab_ = np.stack([self._kde(u[s]) for s in sel])
        return self

    def __call__(self, u, lt):
        pos = np.interp(lt, self.centres_, np.arange(len(self.centres_)))
        b0 = np.floor(pos).astype(int)
        b1 = np.minimum(b0 + 1, len(self.centres_) - 1)
        fb = pos - b0
        gi = np.clip((u - G0) / DG, 0, NG - 1.001)
        i0 = gi.astype(int)
        fi = gi - i0
        t = self.tab_
        v0 = t[b0, i0] * (1 - fi) + t[b0, i0 + 1] * fi
        v1 = t[b1, i0] * (1 - fi) + t[b1, i0 + 1] * fi
        return v0 * (1 - fb) + v1 * fb


def _patient_table(df):
    g = df.groupby("patient_id", sort=False)
    return pd.DataFrame({
        "ac": g.age.mean(),
        "dc": g.age.mean() - g.age_at_diagnosis.first(),
        "span": g.age.max() - g.age.min(),
        "lledd": np.log(g.ledd.mean()),
    })


class _CondGMM:
    """Gaussian mixture over [curve coefs, covariates], conditioned on covariates."""

    def __init__(self, gmm, d):
        self.d, self.pi, self.mu, self.S = d, gmm.weights_, gmm.means_, gmm.covariances_

    def condition(self, x):
        d = self.d
        logw, means, chols, linvs, logdets = [], [], [], [], []
        for pi, mu, S in zip(self.pi, self.mu, self.S):
            Sxx_inv = np.linalg.inv(S[d:, d:])
            dx = x - mu[d:]
            Scx = S[:d, d:]
            L = np.linalg.cholesky(S[:d, :d] - Scx @ Sxx_inv @ Scx.T + 1e-6 * np.eye(d))
            logw.append(np.log(pi) - 0.5 * dx @ Sxx_inv @ dx - 0.5 * np.linalg.slogdet(S[d:, d:])[1])
            means.append(mu[:d] + Scx @ Sxx_inv @ dx)
            chols.append(L)
            linvs.append(np.linalg.inv(L))
            logdets.append(np.log(np.diag(L)).sum())
        logw = np.array(logw)
        return logw - logsumexp(logw), np.array(means), np.array(chols), np.array(linvs), np.array(logdets)


def _mix_logpdf(th, comp):
    logw, means, _, linvs, logdets = comp
    z = [((th - means[k]) @ linvs[k].T) for k in range(len(logw))]
    terms = [logw[k] - 0.5 * (z[k] ** 2).sum(1) - logdets[k] for k in range(len(logw))]
    return logsumexp(np.array(terms), axis=0) - 1.5 * np.log(2 * np.pi)


def _mix_sample(n, comp, rng):
    logw, means, chols, _, _ = comp
    c = rng.choice(len(logw), size=n, p=np.exp(logw))
    return means[c] + np.einsum("nij,nj->ni", chols[c], rng.standard_normal((n, means.shape[1])))


class CurvePosterior:
    """Posterior over each patient's quadratic true-OFF curve, from X only."""

    POST_COLS = ["post_mean", "post_sd", "post_level", "post_slope", "post_curv",
                 "post_ess", "post_q10", "post_q90", "prior_mean"]

    def __init__(self, n_samples=4000, n_iter=4, n_comp=10, seed=0):
        self.n_samples, self.n_iter, self.n_comp, self.seed = n_samples, n_iter, n_comp, seed

    def _obs(self, df):
        zo, zn = self.cal_.z(df)
        return zo, zn - _on_response(df, zo, zn)

    def _covariates(self, df):
        P = _patient_table(df)
        return np.c_[P.dc.fillna(self.med_["dc"]), P.ac, P.lledd.fillna(self.med_["lledd"]), P.span]

    @staticmethod
    def _keys(df):
        return (df.cohort.values == "B"), np.isfinite(df.time_since_intake_off.values)

    def fit(self, df):
        df = df.sort_values(["patient_id", "age"])
        self.cal_ = Calibrator().fit(df)
        zo, zn = self._obs(df)
        lt = np.log(df.target.values + EPS)
        coh, tio = self._keys(df)
        fo = np.isfinite(zo)
        onlyon = np.isfinite(zn) & ~fo
        self.dens_ = {}
        for c in (False, True):
            for k in (False, True):
                m = (coh == c) & (tio == k) & fo
                if m.sum() < 600:
                    m = (coh == c) & fo
                self.dens_[("off", c, k)] = CondDensity().fit(zo[m] - lt[m], lt[m])
            m = (coh == c) & onlyon
            if m.sum() < 600:
                m = onlyon
            self.dens_[("on", c)] = CondDensity().fit(zn[m] - lt[m], lt[m])
        P = _patient_table(df)
        self.med_ = {"dc": np.nanmedian(P.dc), "lledd": np.nanmedian(P.lledd)}
        coefs = []
        for ix in df.groupby("patient_id", sort=False).indices.values():
            t = df.age.values[ix] - df.age.values[ix].mean()
            A = np.c_[np.ones(len(t)), t, t ** 2]
            coefs.append(np.linalg.lstsq(A, df.target.values[ix], rcond=None)[0])
        J = np.c_[np.array(coefs), self._covariates(df)]
        sc = J.std(0)
        g = GaussianMixture(self.n_comp, covariance_type="full", reg_covar=1e-3,
                            random_state=0, n_init=2).fit(J / sc)
        g.means_ = g.means_ * sc
        g.covariances_ = np.array([np.diag(sc) @ S @ np.diag(sc) for S in g.covariances_])
        self.prior_ = _CondGMM(g, 3)
        return self

    def transform(self, df):
        orig = df.index
        df = df.sort_values(["patient_id", "age"])
        zo, zn = self._obs(df)
        coh, tio = self._keys(df)
        Xc = self._covariates(df)
        n, K = len(df), self.n_samples
        out = {k: np.full(n, np.nan) for k in self.POST_COLS}
        for j, (pid, ix) in enumerate(df.groupby("patient_id", sort=False).indices.items()):
            # per-patient seed: a patient's posterior never depends on other rows
            rng = np.random.default_rng([self.seed, zlib.crc32(str(pid).encode())])
            t = df.age.values[ix] - df.age.values[ix].mean()
            Bm = np.c_[np.ones(len(t)), t, t ** 2]
            c = bool(coh[ix[0]])
            o, nn = zo[ix], zn[ix]
            fo = np.isfinite(o)
            onlyon = np.isfinite(nn) & ~fo
            terms = [(self.dens_[("off", c, k)], o[fo & (tio[ix] == k)], fo & (tio[ix] == k))
                     for k in (False, True) if (fo & (tio[ix] == k)).any()]
            if onlyon.any():
                terms.append((self.dens_[("on", c)], nn[onlyon], onlyon))
            comp = self.prior_.condition(Xc[j])
            out["prior_mean"][ix] = Bm @ (np.exp(comp[0]) @ comp[1])
            prop_m = prop_L = None
            for it in range(self.n_iter):
                if it == 0:
                    th = _mix_sample(K, comp, rng)
                    lq = _mix_logpdf(th, comp)
                else:
                    th = prop_m + rng.standard_normal((K, 3)) @ prop_L.T
                    dq = np.linalg.solve(prop_L, (th - prop_m).T).T
                    lq = -0.5 * (dq ** 2).sum(1) - np.log(np.abs(np.diag(prop_L))).sum()
                    lq -= 1.5 * np.log(2 * np.pi)
                T = th @ Bm.T
                lt = np.log(np.maximum(T, 0.0) + EPS)
                ll = np.zeros(K)
                for dens, obs, mm in terms:
                    ll += dens(obs[None, :] - lt[:, mm], lt[:, mm]).sum(1)
                lw = ll + _mix_logpdf(th, comp) - lq
                w = np.exp(lw - lw.max())
                w /= w.sum()
                prop_m = w @ th
                C_w = (th - prop_m).T @ ((th - prop_m) * w[:, None]) + np.diag([1e-2, 1e-4, 1e-6])
                try:
                    prop_L = np.linalg.cholesky(2.0 * C_w)
                except np.linalg.LinAlgError:
                    prop_L = np.diag([3.0, 0.5, 0.05])
            Tp = np.maximum(T, 0.0)
            Tm = w @ Tp
            out["post_mean"][ix] = Tm
            out["post_sd"][ix] = np.sqrt(w @ (Tp - Tm) ** 2)
            order = np.argsort(Tp, axis=0)
            cw = np.cumsum(w[order], axis=0)
            cols = np.arange(len(ix))
            for key, q in (("post_q10", 0.1), ("post_q90", 0.9)):
                sel = np.minimum((cw < q).sum(0), K - 1)
                out[key][ix] = Tp[order[sel, cols], cols]
            out["post_level"][ix], out["post_slope"][ix], out["post_curv"][ix] = prop_m
            out["post_ess"][ix] = 1.0 / (w ** 2).sum()
        return pd.DataFrame(out, index=df.index).loc[orig]


# ── 3. Robust per-patient summary features (X only) ───────────────────────


def _wls(t, v, w, deg):
    A = np.vander(t, deg + 1, increasing=True)
    Aw = A * w[:, None]
    return np.linalg.lstsq(Aw.T @ A + 1e-6 * np.eye(deg + 1), Aw.T @ v, rcond=None)[0]


def _huber_poly(t, v, deg, iters=6, k=0.25):
    w = np.ones_like(v)
    for _ in range(iters):
        c = _wls(t, v, w, deg)
        r = np.abs(v - np.vander(t, deg + 1, increasing=True) @ c)
        w = np.where(r <= k, 1.0, k / np.maximum(r, 1e-9))
    return c


def patient_features(df, zo, zn):
    """Per-visit features summarising every visit of the same patient."""
    n = len(df)
    zv = np.where(np.isfinite(zo) & np.isfinite(zn), 0.5 * (zo + zn), np.where(np.isfinite(zo), zo, zn))
    keys = ["p_med", "p_mean", "p_n", "p_q75", "p_q90", "p_max_rel", "lin_h", "lin_ls", "lin_slope",
            "quad_h", "quad_curv", "k1", "k2", "k4", "nb_prev", "nb_next", "ledd_est", "lshape",
            "z_minus_lshape_med"]
    f = {k: np.full(n, np.nan) for k in keys}
    f.update(z_visit=zv, z_off=zo, z_on=zn)
    age, ledd = df.age.values, df.ledd.values
    for ix in df.groupby("patient_id", sort=False).indices.values():
        tc = age[ix] - age[ix].mean()
        z = zv[ix]
        ok = np.isfinite(z)
        zz, tt = z[ok], tc[ok]
        m = len(zz)
        f["p_n"][ix] = m
        zs = pd.Series(z)
        f["nb_prev"][ix] = zs.ffill().shift(1).values
        f["nb_next"][ix] = zs.bfill().shift(-1).values
        if m == 0:
            continue
        f["p_med"][ix], f["p_mean"][ix] = np.median(zz), zz.mean()
        f["p_q75"][ix], f["p_q90"][ix] = np.quantile(zz, 0.75), np.quantile(zz, 0.9)
        f["p_max_rel"][ix] = zz.max() - np.median(zz)
        if m >= 2 and np.ptp(tt) > 0.3:
            c = _huber_poly(tt, zz, 1)
            f["lin_h"][ix], f["lin_slope"][ix] = c[0] + c[1] * tc, c[1]
            c2 = _wls(tt, zz, np.ones(m), 1)
            f["lin_ls"][ix] = c2[0] + c2[1] * tc
        if m >= 4 and np.ptp(tt) > 0.8:
            c = _huber_poly(tt, zz, 2)
            f["quad_h"][ix], f["quad_curv"][ix] = c[0] + c[1] * tc + c[2] * tc ** 2, c[2]
        for bw, key in ((1.0, "k1"), (2.0, "k2"), (4.0, "k4")):
            W = np.exp(-0.5 * ((tc[:, None] - tt[None, :]) / bw) ** 2)
            f[key][ix] = (W @ zz) / W.sum(1)
        lv = ledd[ix]
        lok = np.isfinite(lv) & (lv > 0)
        if lok.any():
            ll, tl = np.log(lv[lok]), tc[lok]
            if lok.sum() >= 2 and np.ptp(tl) > 0.2:
                deg = 2 if (lok.sum() >= 5 and np.ptp(tl) > 0.5) else 1
                lfit = np.vander(tc, deg + 1, increasing=True) @ _wls(tl, ll, np.ones(lok.sum()), deg)
            else:
                lfit = np.full(len(ix), ll.mean())
            lest = np.where(lok, np.log(np.where(lok, lv, 1.0)), lfit)
            shape = 0.84 * (lest - lest.mean())
            f["ledd_est"][ix], f["lshape"][ix] = lest, shape
            f["z_minus_lshape_med"][ix] = np.median(zz - shape[ok]) + shape
    return pd.DataFrame(f, index=df.index)


def smooth_per_patient(X, pred, deg=2):
    """Project predictions onto a per-patient polynomial in age (X only)."""
    out = np.asarray(pred, dtype=float).copy()
    age = X.age.values
    for ix in X.groupby("patient_id", sort=False).indices.values():
        t = age[ix] - age[ix].mean()
        d = min(deg, len(ix) - 1)
        out[ix] = np.polyval(np.polyfit(t, out[ix], d), t)
    return out


# ── 4. The estimator ──────────────────────────────────────────────────────


class BayesCurveRegressor(RegressorMixin, BaseEstimator):
    """Leak-free true-OFF regressor; expects raw X columns incl. ``patient_id``.

    Parameters
    ----------
    gbm : regressor, optional
        Booster fitted on ``target - posterior_mean``.
    inner_folds : int
        Patient-grouped folds used to cross-fit training posterior features.
    smooth : float in [0, 1]
        Weight of the per-patient quadratic smoothing of final predictions.
    n_samples, n_comp : int
        Importance samples per patient / prior mixture components.
    """

    def __init__(self, gbm=None, inner_folds=4, smooth=0.0, n_samples=4000, n_comp=10, random_state=0):
        self.gbm = gbm
        self.inner_folds = inner_folds
        self.smooth = smooth
        self.n_samples = n_samples
        self.n_comp = n_comp
        self.random_state = random_state

    def _posterior(self):
        return CurvePosterior(n_samples=self.n_samples, n_comp=self.n_comp, seed=self.random_state)

    def _prep(self, X):
        X = X.copy()
        for c in CATS:
            X[c] = pd.Categorical(X[c].astype(str).where(X[c].notna()), categories=self.cats_[c])
        return X

    def _features(self, X, post):
        order = np.lexsort((X.age.values, X.patient_id.astype(str).values))
        Xs = X.iloc[order]
        zo, zn = self.cal_.z(Xs)
        F = patient_features(Xs, zo, zn)
        g = Xs.groupby("patient_id", sort=False, observed=True)
        F["dur"] = (Xs.age - Xs.age_at_diagnosis).values
        F["vrank"] = g.cumcount().values
        F["nvis"] = g.age.transform("size").values
        F["age_c"] = (Xs.age - g.age.transform("mean")).values
        for c in BASE:
            F[c] = Xs[c].values
        F = F.iloc[np.argsort(order)]
        F.index = X.index
        for c in post.columns:
            F[c] = post[c].values
        return F

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        X = X.reset_index(drop=True)
        df = X.assign(target=y)
        self.cats_ = {c: sorted(X[c].dropna().astype(str).unique()) for c in CATS}
        parts = []
        for tr, va in GroupKFold(self.inner_folds).split(X, y, X.patient_id):
            parts.append(self._posterior().fit(df.iloc[tr]).transform(X.iloc[va]))
        train_post = pd.concat(parts).loc[X.index]
        self.posterior_ = self._posterior().fit(df)
        self.cal_ = self.posterior_.cal_
        F = self._features(self._prep(X), train_post)
        self.feature_names_in_ = np.array(list(X.columns), dtype=object)
        self.model_features_ = list(F.columns)
        gbm = self.gbm if self.gbm is not None else HistGradientBoostingRegressor(random_state=self.random_state)
        self.model_ = clone(gbm).fit(F, y - F.post_mean.values)
        return self

    def predict(self, X):
        X = X.reset_index(drop=True)
        post = self.posterior_.transform(X)
        F = self._features(self._prep(X), post)
        pred = self.model_.predict(F) + F.post_mean.values
        if self.smooth > 0:
            pred = self.smooth * smooth_per_patient(X, pred) + (1 - self.smooth) * pred
        return np.maximum(pred, 0.0)
```

---

## Fichier 2 : `experiments/11_bayes_curve.py`

```python
# %% [markdown]
# # Experiment 11 — Bayesian patient curve + residual HGBR (leak-free)
#
# **Leak found in exp 09/10**: `add_patient_trend_features` regresses the
# *target* of earlier visits. In GroupKFold the validation patients get their
# own targets injected, while on Kaggle test these features are all NaN. The
# reported 3.21 was therefore optimistic and does not transfer to test.
#
# This experiment uses **only X columns** of a patient's visits at
# inference time (all visits of a test patient are given in X_test):
#
# 1. calibrate rater and intake-time multiplicative biases of `on`/`off`;
# 2. per-patient Bayesian posterior over a quadratic true-OFF curve
#    (conditional GMM prior, learned non-Gaussian noise densities);
# 3. regularised HGBR on the residual, posterior features cross-fitted;
# 4. per-patient quadratic smoothing of predictions.
#
# Everything that sees `target` is learned in `fit`, so skore's
# GroupKFold-by-patient evaluation is honest end to end.

# %% Imports
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from skore import evaluate

from parkinson.curve import BayesCurveRegressor

# %% Load
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv")
X_test = pd.read_csv("data/X_test.csv")

visits = X_train.merge(y_train, on="Index")
X = visits.drop(columns=["Index", "target"])  # patient_id kept: needed to group visits, never a feature
y = visits["target"].values
groups = visits["patient_id"].values
cv_splits = list(GroupKFold(n_splits=5).split(X, y, groups=groups))

# %% Model
model = BayesCurveRegressor(
    gbm=HistGradientBoostingRegressor(
        max_iter=800, learning_rate=0.02, max_leaf_nodes=15,
        min_samples_leaf=100, l2_regularization=10.0, random_state=0,
    ),
    smooth=0.7,
)

# %% skore evaluation (GroupKFold-5 by patient)
report = evaluate(model, X, y, splitter=cv_splits, n_jobs=5)
print(report.metrics.summarize().frame())
print(report.checks)

# %% Train / test gap per fold (SKD001 guard)
train_rmse = report.metrics.rmse(data_source="train")
test_rmse = report.metrics.rmse(data_source="test")
print("train RMSE:\n", train_rmse)
print("test RMSE:\n", test_rmse)

# %% Optional push to Skore Hub (set PUSH_HUB=1)
if os.environ.get("PUSH_HUB") == "1":
    from skore import Project, login

    from parkinson.hub import load_skore_credentials

    cfg = load_skore_credentials()
    login(mode="hub")
    project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
    project.put("11_bayes_curve", report)

# %% Fit on all training visits + Kaggle submission
final = clone(model).fit(X, y)
submission = X_test[["Index"]].copy()
submission["target"] = final.predict(X_test.drop(columns=["Index"]))
Path("submissions").mkdir(exist_ok=True)
submission.to_csv("submissions/11_bayes_curve.csv", index=False)
print(submission.describe())
```

---

## Fichier 3 (optionnel) : `tests/test_curve.py`

```python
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
```
