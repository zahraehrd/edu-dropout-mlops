"""Configuration Pytest : environnement isolé avec données synthétiques.

Un params.yaml temporaire (chemins absolus, modèles légers) est créé AVANT
l'import du package, puis le pipeline est exécuté une fois pour toute la session.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="edu_mlops_tests_"))

params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
for section in ("data", "paths"):
    for key, value in params[section].items():
        if key.endswith("path") or section == "paths":
            params[section][key] = str(TMP / value)
params["mlflow"]["tracking_uri"] = f"sqlite:///{TMP / 'mlflow.db'}"
params["mlflow"]["artifact_location"] = str(TMP / "mlartifacts")
os.environ.pop("MLFLOW_TRACKING_URI", None)
params["train"]["cv_folds"] = 3
params["train"]["random_forest"]["n_estimators"] = 50
params["train"]["gradient_boosting"]["n_estimators"] = 30
params["automl"]["time_budget"] = 5
(TMP / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
os.environ["EDU_PARAMS"] = str(TMP / "params.yaml")
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


@pytest.fixture(scope="session")
def params_dict() -> dict:
    return params


@pytest.fixture(scope="session")
def raw_data():
    from edu_mlops.synthetic import make_synthetic

    df = make_synthetic(n=600, seed=0)
    raw = Path(params["data"]["raw_path"])
    raw.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw, sep=";", index=False)  # même format que le fichier UCI
    return df


@pytest.fixture(scope="session")
def prepared(raw_data):
    from edu_mlops.prepare import prepare

    return prepare()


@pytest.fixture(scope="session")
def trained(prepared):
    from edu_mlops.train import train

    return train()
