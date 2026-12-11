"""Nettoyage des colonnes, ingénierie de variables et préprocesseur Scikit-learn."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Variables codées numériquement mais catégorielles par nature
CATEGORICAL = [
    "marital_status",
    "application_mode",
    "course",
    "previous_qualification",
    "nacionality",
    "mothers_qualification",
    "fathers_qualification",
    "mothers_occupation",
    "fathers_occupation",
]


def snake(name: str) -> str:
    """'Curricular units 1st sem (approved)' -> 'curricular_units_1st_sem_approved'."""
    name = name.strip().lower().replace("'", "")
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def read_csv_auto(source) -> pd.DataFrame:
    """Lit un CSV séparé par « ; » (format UCI) ou par « , »."""
    if hasattr(source, "read"):
        head = source.read(4096)
        source.seek(0)
        head = head.decode("utf-8", "ignore") if isinstance(head, bytes) else head
    else:
        with open(source, encoding="utf-8") as f:
            head = f.readline()
    first_line = head.splitlines()[0] if head else ""
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    return pd.read_csv(source, sep=sep)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # snake() retire aussi le \t final de « Daytime/evening attendance\t » du CSV UCI
    df.columns = [snake(c) for c in df.columns]
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios de réussite académique (NumPy) — robustes à la division par zéro."""
    df = df.copy()
    for sem in ("1st", "2nd"):
        enrolled = df.get(f"curricular_units_{sem}_sem_enrolled")
        approved = df.get(f"curricular_units_{sem}_sem_approved")
        if enrolled is not None and approved is not None:
            ratio = approved / enrolled.where(enrolled > 0)
            df[f"success_rate_{sem}_sem"] = np.clip(ratio.fillna(0.0), 0.0, 1.0)
    g1 = df.get("curricular_units_1st_sem_grade")
    g2 = df.get("curricular_units_2nd_sem_grade")
    if g1 is not None and g2 is not None:
        df["grade_evolution"] = g2 - g1
        df["mean_grade"] = (g1 + g2) / 2
    return df


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat = [c for c in CATEGORICAL if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    return cat, num


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat, num = split_columns(X)
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                              sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)])
