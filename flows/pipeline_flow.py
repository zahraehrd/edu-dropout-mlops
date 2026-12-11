"""Orchestration Prefect du pipeline complet.

Exécution ponctuelle : python flows/pipeline_flow.py
Planification       : python flows/pipeline_flow.py --serve   (chaque lundi à 06:00)
"""
from __future__ import annotations

import sys

from prefect import flow, get_run_logger, task

from edu_mlops.automl import run_automl
from edu_mlops.download import download
from edu_mlops.explain import explain
from edu_mlops.prepare import prepare
from edu_mlops.train import train

F1_THRESHOLD = 0.60  # porte qualité : en dessous, le modèle n'est pas promu


@task(retries=3, retry_delay_seconds=30)
def t_download():
    download()


@task
def t_prepare():
    train_df, test_df = prepare()
    return {"train": len(train_df), "test": len(test_df)}


@task
def t_train() -> dict:
    return train()


@task
def t_automl() -> dict:
    return run_automl()


@task
def t_explain() -> list[str]:
    return explain()["feature"].head(5).tolist()


@task
def t_quality_gate(metrics: dict) -> bool:
    log = get_run_logger()
    ok = metrics["f1_macro"] >= F1_THRESHOLD
    log.info("F1-macro = %.4f (seuil %.2f) → %s", metrics["f1_macro"], F1_THRESHOLD,
             "VALIDÉ" if ok else "REFUSÉ")
    return ok


@flow(name="edu-dropout-pipeline", log_prints=True)
def pipeline(run_automl_step: bool = True) -> dict:
    t_download()
    sizes = t_prepare()
    metrics = t_train()
    automl = t_automl() if run_automl_step else {"skipped": True}
    top = t_explain()
    promoted = t_quality_gate(metrics)
    summary = {"sizes": sizes, "metrics": {k: metrics[k] for k in ("model", "accuracy", "f1_macro")},
               "automl": automl, "top_features": top, "promoted": promoted}
    print(summary)
    return summary


if __name__ == "__main__":
    if "--serve" in sys.argv:
        pipeline.serve(name="weekly-retrain", cron="0 6 * * 1")
    else:
        pipeline()
