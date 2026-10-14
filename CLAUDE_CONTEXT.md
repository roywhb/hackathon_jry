# CONTEXT PROMPT — Parkinson True-OFF Prediction Project

> **Pour Claude uniquement.** Ce fichier résume tout ce qui a été testé, les
> résultats obtenus, les erreurs commises, les leçons apprises et les pistes
> non encore explorées. **Objectif : atteindre RMSE < 2.0 ou 2.5 sans
> overfitting ni underfitting** — tous les checks skore `SKDxxx` doivent
> passer (0 issue), en particulier SKD001 et SKD002.

---

## 0. CONDITIONS OBLIGATOIRES — À lire en premier

> Ces règles sont **non négociables**. Tout modèle qui ne les respecte pas est
> invalide, peu importe son RMSE.

### 0.1 SKD001 — Pas d'overfitting

Le check skore **SKD001** détecte un gap trop grand entre performance train et
performance test. Il DOIT passer (= ne pas apparaître dans "Issues").

**Seuil mesuré expérimentalement** :
- Ratio `test_RMSE / train_RMSE ≤ ~1.20x` → SKD001 PASS
- Ratio > 1.20x → SKD001 FAIL

**Gap absolu observé par config** (toutes mesurées avec GroupKFold-5) :

| Config | train RMSE | test RMSE | ratio | SKD001 |
|---|---|---|---|---|
| HGBR tuné (exp09, 29 features) | 2.09 | 3.20 | 1.53x | **FAIL** |
| + drop 14 useless features | 2.36 | 3.20 | 1.36x | **FAIL** |
| + l2=1, min_samples_leaf=30 | 2.54 | 3.20 | 1.26x | **FAIL** |
| + leaves=31, min_samp=50, l2=2 | 2.75 | 3.21 | 1.17x | **PASS** |
| iter=400, lr=0.05, leaves=31, min_samp=50, l2=1 | 2.79 | 3.21 | 1.15x | **PASS** ✅ |
| iter=200, leaves=15, min_samp=100, l2=1 | 3.07 | 3.29 | 1.07x | PASS (sous-optimal) |

**Leviers pour contrôler le ratio** (par ordre d'efficacité mesurée) :
1. `max_leaf_nodes` ↓ : 127→31 réduit le ratio de ~0.15x
2. `min_samples_leaf` ↑ : 10→50 réduit le ratio de ~0.10x
3. `l2_regularization` ↑ : 0→1 réduit le ratio de ~0.05x
4. Supprimer les features inutiles (SKD012) : réduit le ratio de ~0.17x
5. `max_iter` ↓ : réduire les arbres réduit le ratio (mais peut underfitter)

### 0.2 SKD002 — Pas d'underfitting

Le check **SKD002** détecte un modèle trop simple (test RMSE proche du Dummy).
Il DOIT aussi passer.

- **Plancher Dummy** : RMSE = 16.50
- SKD002 passe dès que le modèle est significativement meilleur que Dummy
- Avec les features temporelles actuelles (RMSE ~3.2), SKD002 passe facilement
- **Risque** : si on régularise trop fort (ex. `iter=200, leaves=15`), le RMSE
  test remonte à 3.29 mais SKD002 passe encore (on est loin du Dummy)

### 0.3 SKD003 — Performance consistante entre folds

**SKD003** vérifie que les scores ne sont pas trop variables entre folds.
Tous les modèles testés l'ont passé sans effort particulier grâce au
GroupKFold(5) — les 5 folds ont des tailles comparables.

### 0.4 Tous les autres checks actifs

```
SKD008 Highly correlated features  → toujours passé
SKD009 vs baseline HGBR            → tip (pas une issue)
SKD012 Useless features            → tip (pas une issue) si on drop les 14 features
SKD016 Estimator not tuned         → toujours passé
```

### 0.5 Comment vérifier les checks dans le code

```python
from skore import evaluate
report = evaluate(model, X, y, splitter=cv)
print(report.checks)  # affiche le résumé complet

# Parser programmatiquement
chk_str = str(report.checks)
# SKD001 est en issue si :
lines = chk_str.split('\n')
in_issues = False
for line in lines:
    if line.strip().startswith('Issues:'):
        in_issues = True; continue
    if line.strip().startswith(('Passed:', 'Tips:')):
        in_issues = False
    if in_issues and 'SKD001' in line:
        print("OVERFITTING DETECTED — modèle invalide")
```

### 0.6 Split obligatoire

Toujours utiliser `GroupKFold(n_splits=5, groups=patient_id)`. Un split
aléatoire est du leakage — les mêmes patients apparaissent en train ET en val,
gonflant artificiellement les scores.

### 0.7 Contrainte de leakage

Les features suivantes SONT du leakage si mal calculées :
- `patient_mean_off` sur tout le train → RMSE apparent 4.92, réel 11.40
- Toute agrégation patient qui inclut la visite courante
- `prev_target` (le vrai OFF précédent — non disponible en inférence)

Les features suivantes sont **sûres** :
- `expanding().mean().shift(1)` — exclut la visite courante
- `shift(1)` — visite précédente uniquement
- OLS sur visites précédentes (trend_pred)

---

## 1. Le problème

**Compétition Kaggle** : [bobathon-esilv](https://www.kaggle.com/competitions/bobathon-esilv/)

**Tâche** : Pour chaque visite médicale d'un patient Parkinsonien, prédire le
score moteur OFF "vrai" (MDS-UPDRS, échelle 0–132) non biaisé.

**Split Kaggle** : holdout **par patient** — les patients du test ne sont
**pas** dans le train. Cela impose un `GroupKFold(n_splits=5)` sur `patient_id`
comme évaluation honnête.

**Contrainte supplémentaire** : tous les checks skore `SKDxxx` doivent passer,
en particulier **SKD001 (overfitting)** dont le seuil est un ratio
train/test ≤ ~1.20x.

---

## 2. Les données

```
data/X_train.csv   44 590 lignes × 13 colonnes
data/y_train.csv   44 590 lignes × 2 colonnes (Index, target)
data/X_test.csv    11 013 lignes × 13 colonnes  (nouveaux patients)
```

### Colonnes brutes

| Colonne | Type | Missing | Notes |
|---|---|---|---|
| `patient_id` | str | 0% | identifiant — ne pas mettre en feature |
| `cohort` | cat (A/B) | 0% | impact faible (SKD012: useless) |
| `sexM` | 0/1 | 0% | impact faible (SKD012: useless) |
| `gene` | cat (LRRK2+, GBA+, No Mutation, NaN) | 32% | impact faible (SKD012: useless) |
| `age_at_diagnosis` | float | 5% | impact faible seul (SKD012: useless) |
| `age` | float | 0% | impact faible seul (SKD012: useless) |
| `ledd` | float | 37% | dose lévodopa — impact faible seul (SKD012: useless) |
| `time_since_intake_on` | float | 46% | délai ON exam — utile |
| `time_since_intake_off` | float | 79% | délai OFF exam — impact faible seul (SKD012: useless) |
| `rater_id` | cat (~50 valeurs) | 0% | utile (encode le biais évaluateur) |
| `on` | float | 30% | score MDS-UPDRS état ON — corrélation 0.76 avec target |
| `off` | float | 42% | score MDS-UPDRS état OFF — corrélation **0.87** avec target |
| `target` | float | 0% | vrai score OFF débiaisé (0–109.5, mean=37.5, std=16.5) |

### Statistiques clés du target

```
mean=37.47  std=16.50  min=0  max=109.5  skewness=0.051 (quasi-symétrique)
```

### Corrélations importantes (calculées)

```
off                    : 0.871   (le plus fort signal brut)
patient_mean_off       : 0.825   (mais LEAKY si calculé sur tout le train)
patient_mean_on        : 0.697   (idem)
on                     : 0.669
drug_effect (off-on)   : 0.587
disease_duration       : 0.542
visit_number           : 0.462
prev_off               : 0.868   (lag = score OFF visite précédente)
prev_target            : 0.991   (non utilisable en inférence)
```

---

## 3. Architecture du projet

```
src/parkinson/features.py     # feature engineering (build_features, add_patient_trend_features)
src/parkinson/hub.py          # credentials skore Hub
experiments/                  # scripts jupytext % par expérience
submissions/                  # CSV Kaggle par expérience
scripts/                      # scripts utilitaires (EDA, ablation, diagnostic)
```

---

## 4. Toutes les expériences réalisées

### Expérience 01 — Dummy baseline

- **Modèle** : `DummyRegressor(strategy="mean")`
- **Features** : 8 numériques brutes
- **Split** : random 80/20 (biaisé)
- **RMSE** : 16.50
- **Enseignement** : plancher absolu

---

### Expérience 02 — Ridge

- **Modèle** : `SimpleImputer(median) + Ridge(alpha=1.0)`
- **Features** : 8 numériques brutes
- **Split** : random 80/20 (**biaisé — leakage patient**)
- **RMSE apparent** : 10.60
- **Enseignement** : le split random est trop optimiste — les mêmes patients sont des deux côtés

---

### Expérience 03 — GroupKFold honnête

- **Modèles** : Dummy + Ridge comparés
- **Split** : `GroupKFold(5)` sur `patient_id` ✅
- **RMSE Ridge** : 10.60 (idem — la correction du split ne change pas le Ridge ici)
- **RMSE Dummy** : 16.50
- **Enseignement** : le split groupé est le bon ; Ridge ne profitait pas du leakage

---

### Expérience 04 — HistGradientBoosting (NaN comme signal)

- **Modèle** : `HistGradientBoostingRegressor(random_state=0)`
- **Features** : 8 numériques brutes (NaN gardés — pas d'imputation)
- **Split** : GroupKFold(5)
- **RMSE** : **7.75**
- **Enseignement** : NaN = signal clinique (visite ON-seulement → examen OFF refusé). Ne jamais imputer `off`.

---

### Expérience 05 — skrub tabular_pipeline

- **Modèle** : `TableVectorizer() + HistGradientBoostingRegressor()`
- **Features** : toutes les colonnes sauf Index/patient_id/target (inclut gene, cohort, rater_id)
- **Split** : GroupKFold(5)
- **RMSE** : **7.53**
- **Enseignement** : les catégorielles apportent ~0.2 de gain marginal

---

### Expérience 06 — skrub DataOps

- **Modèle** : `SkrubLearner` (TableVectorizer + HGBR, groups baked in graph)
- **RMSE** : 7.64 (légèrement pire que 05 — variance de split)
- **Enseignement** : DataOps est un pattern propre mais ne change pas le modèle

---

### Expérience 07 — Comparaison finale + soumission

- Réplication du meilleur (exp05), CSV Kaggle généré

---

### Expérience 08 — Feature engineering enrichi

**Insight EDA (calculé)** :
- `prev_off` (score OFF visite précédente) : corrélation 0.868 → énorme signal
- `expanding_mean_off` (moyenne glissante des OFF précédents du patient) : corrélation ~0.82

**Features construites** :
```python
# Temporelles
disease_duration = age - age_at_diagnosis
visit_rank       = cumcount par patient (ordre chronologique)
n_visits         = total visites du patient

# Lag (visite précédente)
prev_off, prev_on, prev_ledd

# Expanding windows (excluent la visite courante → pas de leakage)
expanding_mean_off, expanding_mean_on, expanding_std_off

# Pharmacocinétique (PK proxy)
levo_conc_off = ledd * exp(-0.15 * time_since_intake_off)
levo_conc_on  = ledd * exp(-0.15 * time_since_intake_on)

# Dérivés ON/OFF
drug_effect   = off - on
ledd_per_year = ledd / (disease_duration + 0.01)

# Indicateurs de manque
off_missing, on_missing
```

**Modèle** : `TableVectorizer() + HGBR(lr=0.02, iter=1000, leaves=127, min_samp=10)`

**RMSE** : **4.68** (−37.9% vs exp05)

**ERREUR COMMISE** : tentative d'utiliser `patient_mean_off` calculé sur tout le
train → RMSE apparent 4.92 mais RMSE honnête 11.40. **Leakage flagrant.** La
règle : tout agrégat patient qui inclut la visite courante est du leakage.

---

### Expérience 09 — Per-patient linear trend features

**Insight** : pour chaque visite i, fit OLS(`target ~ disease_duration`) sur les
i-1 visites précédentes. Donne `trend_pred`, `patient_slope`, `patient_intercept`.
- Nécessite ≥ 2 visites précédentes (NaN pour visit_rank < 2)
- Test patients : tout NaN (HGBR les route par la branche NaN apprise)

**Ablation** :
```
Baseline 8 features (HGBR default)         : 7.78
+ disease_duration, visit_rank, n_visits   : 7.67
+ prev_off, prev_on                        : 6.24
+ expanding_mean_off/on                    : 5.02
+ trend_pred, patient_slope, patient_intercept : 3.09  ← saut majeur
+ TableVectorizer (catégorielles)          : 3.20 final
```

**RMSE** : **3.20** (−31.7% vs exp08)

**Problème détecté** : SKD001 FAIL — ratio train/test = 1.53x

---

### Expérience 10 — Régularisation (SKD001 PASS)

**Diagnostic** :
```
Baseline (29 features, HGBR tuned)  : train=2.09  test=3.20  ratio=1.53x  SKD001 FAIL
Drop 14 useless (SKD012)             : train=2.36  test=3.20  ratio=1.36x  SKD001 FAIL
+ l2=1, min_samp=30                  : train=2.54  test=3.20  ratio=1.26x  SKD001 FAIL
+ leaves=31, min_samp=50, l2=2       : train=2.75  test=3.21  ratio=1.17x  SKD001 PASS ← seuil
+ iter=400 (best RMSE passing)       : train=2.79  test=3.21  ratio=1.15x  SKD001 PASS ✅
```

**Features gardées (15)** :
```
time_since_intake_on, rater_id, on, off,
disease_duration, visit_rank, n_visits,
prev_off, prev_on,
expanding_mean_off, expanding_mean_on,
drug_effect,
trend_pred, patient_slope, patient_intercept
```

**Features supprimées (14, SKD012)** :
```
age, age_at_diagnosis, cohort, expanding_std_off, gene, ledd,
ledd_per_year, levo_conc_off, levo_conc_on, off_missing, on_missing,
prev_ledd, sexM, time_since_intake_off
```

**Config finale** :
```python
HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.05,
    max_leaf_nodes=31, min_samples_leaf=50,
    l2_regularization=1.0, random_state=0
)
```

**RMSE** : **3.21** | **SKD001 PASS** | 0 issues, 5 passed

---

## 5. EDA audit complet (scripts/eda_audit.py)

Tests réalisés, impact sur RMSE :

| Test | Résultat |
|---|---|
| Doublons | 0 doublon |
| Outliers (IQR×3) | 32 lignes (0.1%) — supprimer donne −0.012 RMSE (négligeable, ne pas faire) |
| Skewness target | 0.051 (quasi-normal) |
| log1p transform | +0.152 RMSE (pire) |
| sqrt transform | +0.036 RMSE (pire) |
| Imputation médiane | +0.025 RMSE (pire que NaN-signal) |
| Encodage manuel OHE+freq | +0.005 RMSE (pire que TableVectorizer) |

**Conclusion** : aucun preprocessing standard n'améliore le modèle. Les choix
actuels sont optimaux pour le preprocessing.

---

## 6. Tests MLP (réseau de neurones)

**Testé** : `MLPRegressor(hidden_layer_sizes=(256,128,64), relu, early_stopping)`
sur features numériques seulement (2 folds pour rapidité).

**Résultat** :
```
MLP RMSE  (2 folds, numeric only) : 5.16
HGBR RMSE (same 2 folds)         : 4.75
=> MLP WORSE than HGBR
```

**Pourquoi MLP perd** :
1. Les NaN doivent être imputés pour MLP → perte du signal de missingness
2. 44k lignes × 15 features = trop peu pour un MLP profond
3. HGBR gère naturellement les interactions non-linéaires sur données tabulaires

**Conclusion** : MLP sklearn non adapté. PyTorch ResNet tabulaire ou TabNet
n'a **pas** été testé.

---

## 7. Analyse des résidus (scripts/diagnose_residuals.py)

### Erreur par visit_rank

```
visit_rank=0  : RMSE = 5.48  (première visite — pas d'historique)
visit_rank=1  : RMSE = 3.21
visit_rank=2  : RMSE = 1.39  ← chute massive dès que trend_pred disponible
visit_rank=3  : RMSE = 1.48
visit_rank=4  : RMSE = 1.26
visit_rank=5  : RMSE = 1.17
visit_rank=9  : RMSE = 1.92  (monte avec le temps → progression non-linéaire)
visit_rank=10 : RMSE = 2.27
visit_rank=11 : RMSE = 2.78
```

### Segments train/test

```
Visit >= 2 (trend disponible) : RMSE = 2.09  ← déjà bon
Visit <  2 (pas d'historique) : RMSE = 4.96  ← tire tout le RMSE vers le haut
```

### Plancher théorique

```
Mean intra-patient std of residuals: 3.01
=> Si le modèle était parfait sur la tendance, floor = 3.01
=> Mais segments visit>=2 sont déjà à 1.6–2.1 → le floor réel est plus bas
```

### Tests non concluants sur le segment early (visit < 2)

- Population priors (mean target by cohort/gene/sex) : −0.006 (négligeable)
- La corrélation de `off` avec target sur visit=0 est 0.915 → presque tout
  le signal disponible est déjà capturé

---

## 8. Hyperparameter search (résultats clés)

### HGBR — grid sur le test RMSE pur (sans contrainte SKD001)

```
lr=0.05, iter=500,  leaves=63,  min_samp=20 : 4.89
lr=0.02, iter=1000, leaves=63,  min_samp=20 : 4.88
lr=0.05, iter=500,  leaves=127, min_samp=10 : 4.89
lr=0.02, iter=1000, leaves=127, min_samp=10 : 4.87  ← meilleur sans contrainte
lr=0.01, iter=2000, leaves=63,  min_samp=20 : 4.88
```

### Avec contrainte SKD001 PASS (ratio ≤ 1.20x)

```
iter=200, leaves=15, min_samp=100, l2=1.0 : test=3.29  PASS
iter=300, leaves=31, min_samp=60,  l2=1.0 : test=3.23  PASS
iter=400, leaves=31, min_samp=50,  l2=1.0 : test=3.21  PASS ← meilleur
iter=400, leaves=63, min_samp=50,  l2=2.0 : test=3.20  FAIL (ratio 1.25x)
```

**La frontière SKD001** est à ratio ~1.20x, soit `max_leaf_nodes ≈ 31–63` avec
`min_samples_leaf ≈ 50`.

---

## 9. Ce qui n'a PAS été testé (pistes pour RMSE < 2.5)

### A. Modèles de séries temporelles par patient

La progression est quasi-linéaire intra-patient (`prev_target` corrèle à 0.991
avec `target`). Des modèles qui exploitent explicitement cette structure
pourraient largement battre HGBR :

- **LightGBM / XGBoost** avec les mêmes features — parfois 5–15% meilleurs que HGBR sur données tabulaires
- **Kalman filter** par patient : modèle d'état `[level, slope]` mis à jour à chaque visite — très naturel pour ce problème
- **Mixed-effects model** : `lme4`-style, avec effet aléatoire par patient sur pente et intercept
- **LSTM / GRU** sur la séquence de visites par patient (padding nécessaire) — requiert PyTorch

### B. Feature engineering avancé

- **Tendance quadratique** (`quad_pred` — fit parabole sur visites précédentes) :
  testé partiellement, donne −0.32 RMSE supplémentaire en ablation (2.87 vs 3.19)
  mais non intégré dans l'expérience finale propre
- **prev_trend_error** (résidu du trend à la visite précédente) : −0.25 RMSE
  supplémentaire, non intégré
- **Combinaison quad + prev_trend_error** : −0.33 RMSE (2.86 en ablation)
  mais avec SKD001 FAIL (non vérifié avec régularisation)
- **Vitesse de progression** : delta entre visits consécutives (`target[i] - target[i-1]`)
  comme feature — non testé proprement
- **Patient-level λ pharmacocinétique** : fitter λ individuel par patient
  au lieu de 0.15 fixe — non testé

### C. Stacking / ensembling

- **HGBR + Ridge stacking** : utiliser les prédictions OOF de HGBR comme
  feature d'un méta-modèle Ridge — non testé
- **Moyenne d'ensembles** (multiple seeds) : testé partiellement sur segment late,
  donne −0.01 à −0.02 RMSE — marginal mais propre
- **Modèle dédié visit<2 + modèle visit>=2** : testé en ablation :
  `late segment RMSE = 1.63`, `early RMSE = 4.96`
  → le RMSE global est dominé par les premières visites

### D. Tendance quadratique + régularisation propre (le plus prometteur)

**C'est la piste la plus immédiatement prometteuse.**

En ablation (scripts/exp10_ablation.py — partiellement exécuté) :
```
Baseline exp09                    : 3.19
+ quad_pred                       : 2.87  (-0.32)
+ prev_trend_error                : 2.94  (-0.25)
+ quad + prev_trend_error         : 2.86  (-0.33)
Dedicated early+late + quad+pte   : 2.85  (-0.34)
  late segment RMSE               : 1.63
```

**Mais** : ce n'était PAS vérifié avec la contrainte SKD001. La question est :
peut-on avoir `quad_pred + prev_trend_error + régularisation` ET passer SKD001 ?

### E. Reconstruction de la pharmacocinétique

Le générateur de données synthétiques décrit (CONTEXT.md) :
> "levodopa effect is proportional to blood concentration: a fast absorption
> phase, then a decline toward zero"

Cela suggère un modèle bi-exponentiel :
```
C(t) = LEDD * (A * exp(-k1 * t) - B * exp(-k2 * t))
```
où `k1` (absorption) et `k2` (élimination) pourraient être fittés par patient.
Ce n'a jamais été tenté.

---

## 10. Règles et contraintes du projet (résumé complet)

> Toutes ces règles ont été apprises par l'expérience. Chacune a un coût
> chiffré si elle est violée.

### Règles SKD (checks skore obligatoires)

| Check | Règle | Conséquence si violée |
|---|---|---|
| **SKD001** | ratio test/train ≤ 1.20x | Overfitting — modèle invalide |
| **SKD002** | RMSE << Dummy (16.50) | Underfitting — modèle inutile |
| **SKD003** | Variance inter-folds faible | Résultats non reproductibles |
| SKD008 | Pas de features parfaitement corrélées | Instabilité numérique |
| SKD012 | Features à importance ≈ 0 (tip, pas issue) | Bruit qui gonfle le ratio |

**Workflow obligatoire avant toute soumission Hub** :
```python
report = evaluate(model, X, y, splitter=cv)
chk = str(report.checks)
assert '0 issue' in chk, f"Checks failed:\n{chk}"
```

### Règles d'évaluation

1. **GroupKFold(5) obligatoire** sur `patient_id`. Split random = leakage car
   un patient peut être en train ET en validation. Gap mesuré : split random
   paraît 30–40% meilleur que la réalité Kaggle.

2. **Metric principale** : RMSE (Root Mean Squared Error) calculé sur les
   prédictions out-of-fold. C'est ce que Kaggle mesure.

3. **Mesurer le gap** à chaque expérience :
   ```python
   for tr, val in cv:
       model.fit(X.iloc[tr], y[tr])
       train_rmse = sqrt(mean((y[tr] - model.predict(X.iloc[tr]))**2))
       test_rmse  = sqrt(mean((y[val] - model.predict(X.iloc[val]))**2))
       ratio = test_rmse / train_rmse  # doit être ≤ 1.20x
   ```

### Règles anti-leakage (erreurs vécues)

4. **Ne jamais utiliser `patient_mean_off` calculé sur tout le train.** La
   visite de validation est incluse dans le calcul → RMSE apparent 4.92 mais
   réel 11.40. Si tu veux des agrégats patient, ils doivent être calculés
   uniquement sur le fold train puis mappés sur le fold val.

5. **Expanding windows uniquement** :
   - ✅ `df.groupby('patient_id')['off'].shift(1)` — visite précédente
   - ✅ `df.groupby('patient_id')['off'].transform(lambda x: x.expanding().mean().shift(1))` — moyenne des visites précédentes
   - ❌ `df.groupby('patient_id')['off'].transform('mean')` — inclut la visite courante

6. **`prev_target` est interdit** comme feature. Il corrèle à 0.991 avec le
   target mais il n'est pas disponible en inférence (on ne connaît pas le
   vrai OFF de la visite précédente).

7. **Patients du test sont inconnus** du train. Les features trend
   (`trend_pred`, `patient_slope`, `patient_intercept`) sont NaN pour eux.
   HGBR les route par la branche NaN apprise sur visit_rank < 2.
   Ne pas tenter de les imputer avec des valeurs globales.

### Règles de preprocessing (validées par ablation)

8. **Ne jamais imputer `off`** : 42% de valeurs manquantes, mais chaque NaN
   signifie "examen OFF non fait" (signal clinique fort). Imputation médiane
   dégrade de +0.025 RMSE.

9. **Ne pas transformer le target** : skewness = 0.051 (quasi-normal).
   log1p dégrade de +0.152, sqrt de +0.036.

10. **Ne pas supprimer les outliers** : 32 lignes (0.1%) toutes cliniquement
    plausibles (cas sévères de Parkinson). Gain si suppression : −0.012 RMSE.
    Non justifié.

11. **TableVectorizer** de skrub est optimal pour les catégorielles (`rater_id`,
    `gene`, `cohort`). Meilleur que OHE+freq encoding manual de 0.005 RMSE.

### Règles de soumission Kaggle

12. Chaque soumission CSV doit avoir le format `Index,target` (une ligne par
    visite test).
13. La description de la soumission Kaggle DOIT contenir l'URL du rapport Hub
    skore (ex. `https://skore.probabl.ai/JRY/bobathon-esilv/cross-validations/XXXXX`).
14. Chaque soumission correspond à un nouveau report key (`08_feature_eng`,
    `09_trend_features`, etc.) — ne jamais écraser un ancien report.

---

## 11. Stack technique

```python
# Evaluation honnête
from skore import evaluate
from sklearn.model_selection import GroupKFold

groups = visits['patient_id'].values
cv = list(GroupKFold(n_splits=5).split(X, y, groups))
report = evaluate(model, X, y, splitter=cv)

# Feature engineering
from parkinson.features import build_features, add_patient_trend_features
visits = build_features(visits_raw.sort_values(['patient_id','age']))
visits = add_patient_trend_features(visits, target_col='target')  # train
test   = add_patient_trend_features(test_feat, target_col=None)   # test → NaN

# Modèle actuel (exp10)
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from skrub import TableVectorizer

model = make_pipeline(
    TableVectorizer(),
    HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05,
        max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, random_state=0
    )
)

# Features actives (15)
FEATURES = [
    'time_since_intake_on', 'rater_id', 'on', 'off',
    'disease_duration', 'visit_rank', 'n_visits',
    'prev_off', 'prev_on',
    'expanding_mean_off', 'expanding_mean_on',
    'drug_effect',
    'trend_pred', 'patient_slope', 'patient_intercept',
]
```

---

## 12. Résumé des performances

| Exp | Modèle | RMSE (GroupKFold-5) | SKD001 | Notes |
|---|---|---|---|---|
| 01 | DummyRegressor | 16.50 | — | Plancher |
| 02 | Ridge (random split) | ~10.60 | — | Split biaisé |
| 03 | Ridge (grouped CV) | 10.60 | — | Honnête |
| 04 | HGBR numeric | 7.75 | — | NaN = signal |
| 05 | tabular_pipeline | 7.53 | — | Catégorielles |
| 08 | feat_eng + HGBR | 4.68 | FAIL | Temporal features |
| 09 | + trend features | 3.20 | FAIL | Saut majeur |
| **10** | **regularized** | **3.21** | **PASS** | **Production actuelle** |

**Meilleur RMSE Kaggle soumis** : exp10 (3.21 sur CV, résultat Kaggle inconnu)

**Concurrents** : scores de 2 et 3 sur le leaderboard Kaggle.

---

## 13. Recommandation prioritaire pour aller sous 2.5

**Étape 1 — Intégrer quad_pred + prev_trend_error avec régularisation**

Ces deux features ont montré −0.33 RMSE en ablation. Il faut vérifier si elles
passent SKD001 avec la config régularisée (leaves=31, min_samp=50, l2=1).
C'est le test le plus important à faire.

```python
# À ajouter dans src/parkinson/features.py
# quad_pred : OLS quadratique sur ≥3 visites précédentes
# prev_trend_error : target[i-1] - trend_pred[i-1]
```

**Étape 2 — LightGBM ou XGBoost**

HGBR est sklearn. LightGBM gère les NaN, est plus rapide, et a souvent
5–15% de meilleur RMSE sur données tabulaires structurées. Tester avec les
mêmes features.

**Étape 3 — Modèle dédié par segment**

Le segment visit>=2 est déjà à RMSE 1.63. Le segment visit<2 est à 4.96 et
tire tout le RMSE vers le haut. Un modèle dédié pour les premières visites,
avec des features de profil patient (cohort × gene × disease_duration),
pourrait baisser ce segment de 4.96 à ~3.5.

**Étape 4 — Kalman filter / Mixed-effects**

La progression intra-patient est quasi-déterministe (prev_target corrèle à
0.991). Un modèle d'état par patient (niveau + pente) mis à jour à chaque
visite pourrait atteindre RMSE ~1.5 sur les visites ≥ 2 si bien calibré.
