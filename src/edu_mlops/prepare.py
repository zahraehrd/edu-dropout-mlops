"""Étape 2 — Préparation des données (Pandas / NumPy) et découpage train/test stratifié.

Usage : python -m edu_mlops.prepare
"""
from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from edu_mlops.config import TARGET_CLASSES, load_params, path
from edu_mlops.features import add_features, clean_columns, read_csv_auto


def validate(df: pd.DataFrame, target: str) -> None:
    """Contrôles qualité minimaux : la cible existe et ne contient que les 3 classes."""
    if target not in df.columns:
        raise ValueError(f"Colonne cible '{target}' absente. Colonnes : {list(df.columns)[:10]}…")
    unknown = set(df[target].unique()) - set(TARGET_CLASSES)
    if unknown:
        raise ValueError(f"Classes inattendues dans la cible : {unknown}")


def prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = load_params()["data"]
    df = read_csv_auto(path(p["raw_path"]))
    df = clean_columns(df)
    validate(df, p["target"])

    before = len(df)
    df = df.drop_duplicates()
    df = add_features(df)

    train, test = train_test_split(
        df, test_size=p["test_size"], random_state=p["random_state"], stratify=df[p["target"]]
    )
    train.to_csv(path(p["train_path"]), index=False)
    test.to_csv(path(p["test_path"]), index=False)

    profile = {
        "rows_raw": before,
        "rows_after_dedup": len(df),
        "n_features": df.shape[1] - 1,
        "missing_values": int(df.isna().sum().sum()),
        "class_distribution": df[p["target"]].value_counts(normalize=True).round(4).to_dict(),
    }
    with open(path(load_params()["paths"]["data_profile"]), "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)
    print(f"[prepare] train={len(train)} test={len(test)} | {profile['class_distribution']}")
    return train, test


if __name__ == "__main__":
    prepare()
