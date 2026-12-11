"""Chargement du modèle et prédiction — partagé par l'API et Streamlit."""
from __future__ import annotations

import os
from functools import lru_cache

import joblib
import pandas as pd

from edu_mlops.config import load_params, path
from edu_mlops.features import add_features, clean_columns


@lru_cache(maxsize=1)
def get_model():
    model_path = os.getenv("MODEL_PATH") or path(load_params()["paths"]["model"])
    return joblib.load(model_path)


def predict_records(records: list[dict]) -> list[dict]:
    """Prend des dictionnaires « bruts » (noms UCI ou snake_case) et renvoie classe + probabilités."""
    model = get_model()
    df = add_features(clean_columns(pd.DataFrame(records)))
    expected = list(model.feature_names_in_)
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Variables manquantes : {missing}")
    proba = model.predict_proba(df[expected])
    classes = list(model.classes_)
    return [
        {
            "prediction": classes[int(row.argmax())],
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, row, strict=True)},
        }
        for row in proba
    ]
