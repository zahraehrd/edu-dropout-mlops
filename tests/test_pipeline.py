import json
from pathlib import Path

import pandas as pd
import pytest

from edu_mlops.prepare import validate


def test_prepare_split_is_stratified(prepared, params_dict):
    train, test = prepared
    assert len(train) > len(test) > 0
    t = params_dict["data"]["target"]
    diff = (train[t].value_counts(normalize=True) - test[t].value_counts(normalize=True)).abs()
    assert diff.max() < 0.03


def test_validate_rejects_unknown_class():
    with pytest.raises(ValueError):
        validate(pd.DataFrame({"target": ["Dropout", "Unknown"]}), "target")


def test_training_produces_model_and_metrics(trained, params_dict):
    assert Path(params_dict["paths"]["model"]).exists()
    metrics = json.loads(Path(params_dict["paths"]["metrics"]).read_text())
    assert set(metrics["cv_f1_macro"]) == {"random_forest", "gradient_boosting",
                                          "logistic_regression"}
    # Sur les données synthétiques, le signal est fort : le modèle doit battre le hasard (≈0.33)
    assert trained["f1_macro"] > 0.5


def test_explainability_outputs(trained, params_dict):
    from edu_mlops.explain import explain

    importance = explain(n_background=50, n_explain=50)
    assert importance["mean_abs_shap"].is_monotonic_decreasing
    assert Path(params_dict["paths"]["shap_summary"]).exists()
    assert Path(params_dict["paths"]["lime_example"]).exists()


@pytest.mark.slow
def test_automl_runs(prepared, params_dict):
    from edu_mlops.automl import run_automl

    result = run_automl()
    assert result["test_f1_macro"] > 0.4
