"""Étape 4 (optionnelle) — Exploration AutoML avec FLAML.

Usage : python -m edu_mlops.automl
FLAML cherche le meilleur algorithme et ses hyperparamètres dans un budget de temps.
Le résultat sert de référence : si FLAML bat nettement le modèle Scikit-learn,
on reporte l'algorithme/les hyperparamètres trouvés dans params.yaml.
"""
from __future__ import annotations

import json

import mlflow
from flaml import AutoML
from sklearn.metrics import accuracy_score, f1_score

from edu_mlops.config import load_params, path
from edu_mlops.features import build_preprocessor
from edu_mlops.train import load_split, setup_mlflow


def run_automl() -> dict:
    params = load_params()
    cfg = params["automl"]
    out = path(params["paths"]["automl_metrics"])
    if not cfg.get("enabled", True):
        out.write_text(json.dumps({"skipped": True}), encoding="utf-8")
        print("[automl] désactivé dans params.yaml")
        return {"skipped": True}

    X_train, y_train, X_test, y_test = load_split()
    prep = build_preprocessor(X_train).fit(X_train)
    Xtr, Xte = prep.transform(X_train), prep.transform(X_test)

    setup_mlflow()
    with mlflow.start_run(run_name="flaml-automl"):
        automl = AutoML()
        automl.fit(
            Xtr, y_train,
            task="classification",
            metric=cfg["metric"],
            time_budget=cfg["time_budget"],
            estimator_list=cfg["estimator_list"],
            seed=params["data"]["random_state"],
            mlflow_logging=False,
            verbose=0,
        )
        y_pred = automl.predict(Xte)
        result = {
            "best_estimator": automl.best_estimator,
            "best_config": automl.best_config,
            "best_cv_loss": round(float(automl.best_loss), 4),
            "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
            "test_f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
        }
        mlflow.log_param("best_estimator", automl.best_estimator)
        mlflow.log_params({f"cfg_{k}": v for k, v in automl.best_config.items()})
        mlflow.log_metric("test_f1_macro", result["test_f1_macro"])
        mlflow.log_metric("test_accuracy", result["test_accuracy"])

    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[automl] meilleur = {result['best_estimator']} | F1-macro test = {result['test_f1_macro']}")
    return result


if __name__ == "__main__":
    run_automl()
