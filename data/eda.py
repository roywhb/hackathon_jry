# %% [markdown]
# # EDA: Parkinson true-OFF motor score prediction
#
# Exploratory data analysis of the bobathon-esilv dataset, run before
# designing a model.
#
# - **Raw data** is read-only — three CSVs in `data/`.
# - **Outputs** go to `data/`: one `eda_<table>.html` per table,
#   summarised in `eda.md`.

# %%
import json
from pathlib import Path

import pandas as pd
import skrub

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EDA_DIR = PROJECT_ROOT / "data"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Load the raw data
#
# Three tables: features (train), target (train), features (test).
# We join X_train + y_train to get the full labelled dataset for EDA.

# %%
X_train = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
X_test  = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")

# Full labelled table for the main EDA
TRAIN = X_train.merge(y_train, on="Index")

{"X_train": X_train.shape, "y_train": y_train.shape,
 "X_test": X_test.shape, "TRAIN (merged)": TRAIN.shape}  # noqa: B018

# %% [markdown]
# ## Table overview — training set (features + target)
#
# Per-column dtypes, missingness, cardinality.
# Saved to `data/eda_train.html`.

# %%
report_train = skrub.TableReport(TRAIN, title="Parkinson train (X+y)", verbose=0)
report_train.write_html(EDA_DIR / "eda_train.html")

summary = json.loads(report_train.json())
n_rows  = summary.get("n_rows")
overview = [
    {
        "column":   col.get("name"),
        "dtype":    col.get("dtype"),
        "null_pct": round(col.get("null_proportion", 0) * 100, 1),
        "n_unique": col.get("n_unique"),
    }
    for col in summary.get("columns", [])
]
{"n_rows": n_rows, "n_columns": len(overview), "columns": overview}  # noqa: B018

# %% [markdown]
# ## Table overview — test set (features only)
#
# Saved to `data/eda_test.html`.

# %%
report_test = skrub.TableReport(X_test, title="Parkinson test (X only)", verbose=0)
report_test.write_html(EDA_DIR / "eda_test.html")

summary_test = json.loads(report_test.json())
overview_test = [
    {
        "column":   col.get("name"),
        "dtype":    col.get("dtype"),
        "null_pct": round(col.get("null_proportion", 0) * 100, 1),
        "n_unique": col.get("n_unique"),
    }
    for col in summary_test.get("columns", [])
]
{"n_rows_test": summary_test.get("n_rows"), "columns": overview_test}  # noqa: B018

# %% [markdown]
# ## Target analysis
#
# Distribution of `target` (true OFF MDS-UPDRS score) — regression task.

# %%
TARGET = "target"
target_col = next(
    (col for col in summary.get("columns", []) if col.get("name") == TARGET),
    None,
)
target_col  # noqa: B018

# %% [markdown]
# ## Structure signals
#
# Datetime columns and high-cardinality id / group columns — inform
# the CV splitter choice.

# %%
datetime_cols = [
    col.get("name")
    for col in summary.get("columns", [])
    if "date" in str(col.get("dtype", "")).lower()
]
unique_ratio = sorted(
    (
        {
            "column":       col.get("name"),
            "unique_ratio": (col.get("n_unique") or 0) / n_rows if n_rows else None,
            "n_unique":     col.get("n_unique"),
        }
        for col in summary.get("columns", [])
    ),
    key=lambda r: (r["unique_ratio"] is not None, r["unique_ratio"]),
    reverse=True,
)
{"datetime_cols": datetime_cols, "top_unique_ratio": unique_ratio[:10]}  # noqa: B018

# %% [markdown]
# ## Patient structure
#
# How many patients, visits per patient, train vs test overlap.

# %%
n_patients_train = TRAIN["patient_id"].nunique()
n_patients_test  = X_test["patient_id"].nunique()
overlap          = set(TRAIN["patient_id"]) & set(X_test["patient_id"])
visits_per_patient = TRAIN.groupby("patient_id").size()

{
    "n_patients_train":    n_patients_train,
    "n_patients_test":     n_patients_test,
    "train_test_overlap":  len(overlap),
    "visits_per_patient":  {
        "min":    int(visits_per_patient.min()),
        "median": float(visits_per_patient.median()),
        "mean":   round(float(visits_per_patient.mean()), 1),
        "max":    int(visits_per_patient.max()),
    },
}  # noqa: B018

# %% [markdown]
# ## Associations
#
# Pairwise column associations. Strong feature↔target links are
# candidate predictors; suspiciously perfect ones may signal leakage.

# %%
assoc = skrub.column_associations(TRAIN)
rows = (
    assoc.to_dicts()
    if hasattr(assoc, "to_dicts")
    else assoc.to_dict(orient="records")
)
target_links = [
    row for row in rows
    if row["left_column_name"] == TARGET or row["right_column_name"] == TARGET
]
{"with_target": target_links[:15], "strongest_overall": rows[:10]}  # noqa: B018

# %% [markdown]
# ## Summary
#
# Findings and modelling implications are written in `data/eda.md`.
