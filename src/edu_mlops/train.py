"""Étape 3 — Entraînement Scikit-learn + suivi MLflow.

Usage : python -m edu_mlops.train
Compare trois modèles en validation croisée, garde celui défini dans params.yaml,
l'évalue sur le jeu de test et journalise tout dans MLflow.
"""
from __future__ import annotations

import json
import os

import joblib
import matplotlib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from edu_mlops.config import TARGET_CLASSES, load_params, path
from edu_mlops.features import build_preprocessor

matplotlib.use("Agg")  # rendu sans écran (serveur, CI, Docker)

ESTIMATORS = {
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "logistic_regression": LogisticRegression,
}


def load_split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    p = load_params()["data"]
    train = pd.read_csv(path(p["train_path"]))
    test = pd.read_csv(path(p["test_path"]))
    t = p["target"]
    return train.drop(columns=t), train[t], test.drop(columns=t), test[t]


def make_pipeline(name: str, X: pd.DataFrame) -> Pipeline:
    params = dict(load_params()["train"].get(name, {}))
    if name != "logistic_regression":
        params["random_state"] = load_params()["data"]["random_state"]
    return Pipeline([("prep", build_preprocessor(X)), ("clf", ESTIMATORS[name](**params))])


def setup_mlflow() -> None:
    """Backend SQLite + artefacts locaux. MLFLOW_TRACKING_URI (env) a priorité,
    ce qui permet de pointer vers un serveur MLflow distant sans changer le code."""
    cfg = load_params()["mlflow"]
    uri = os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"])
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = "sqlite:///" + str(path(uri.removeprefix("sqlite:///")).resolve())
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(cfg["experiment_name"]) is None:
        mlflow.create_experiment(
            cfg["experiment_name"],
            artifact_location=path(cfg.get("artifact_location", "mlartifacts")).resolve().as_uri(),
        )
    mlflow.set_experiment(cfg["experiment_name"])


def train() -> dict:
    params = load_params()
    X_train, y_train, X_test, y_test = load_split()
    setup_mlflow()
    cv = StratifiedKFold(params["train"]["cv_folds"], shuffle=True,
                         random_state=params["data"]["random_state"])

    # 1) Comparaison des modèles candidats (un run MLflow par modèle)
    cv_scores = {}
    for name in ESTIMATORS:
        with mlflow.start_run(run_name=f"cv-{name}"):
            pipe = make_pipeline(name, X_train)
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
            cv_scores[name] = float(scores.mean())
            mlflow.log_params({"model": name, **params["train"].get(name, {})})
            mlflow.log_metric("cv_f1_macro", cv_scores[name])
            mlflow.log_metric("cv_f1_macro_std", float(scores.std()))
            print(f"[train] {name:<20} CV F1-macro = {scores.mean():.4f} ± {scores.std():.4f}")

    # 2) Modèle retenu : entraînement complet + évaluation sur le test
    chosen = params["train"]["model"]
    with mlflow.start_run(run_name=f"final-{chosen}"):
        pipe = make_pipeline(chosen, X_train).fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = {
            "model": chosen,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
            "f1_dropout": round(f1_score(y_test, y_pred, labels=["Dropout"], average="macro"), 4),
            "cv_f1_macro": {k: round(v, 4) for k, v in cv_scores.items()},
        }
        mlflow.log_params({"model": chosen, **params["train"].get(chosen, {})})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})

        report = classification_report(y_test, y_pred, labels=TARGET_CLASSES, output_dict=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=TARGET_CLASSES,
                                                cmap="Blues", ax=ax)
        ax.set_title(f"Matrice de confusion — {chosen}")
        fig.tight_layout()
        fig.savefig(path(params["paths"]["confusion_matrix"]), dpi=120)
        plt.close(fig)

        joblib.dump(pipe, path(params["paths"]["model"]))
        with open(path(params["paths"]["metrics"]), "w", encoding="utf-8") as f:
            json.dump({**metrics, "classification_report": report}, f, indent=2)

        mlflow.log_artifact(str(path(params["paths"]["confusion_matrix"])))
        mlflow.log_artifact(str(path(params["paths"]["metrics"])))
        # cloudpickle : format simple et portable pour un modèle que l'on a soi-même entraîné
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            serialization_format="cloudpickle",
            signature=infer_signature(X_test, pipe.predict(X_test)),
            input_example=X_test.head(3),
            registered_model_name=params["mlflow"]["registered_model_name"],
        )

    print(f"[train] Modèle final {chosen} : accuracy={metrics['accuracy']} "
          f"F1-macro={metrics['f1_macro']}")
    return metrics


if __name__ == "__main__":
    train()
