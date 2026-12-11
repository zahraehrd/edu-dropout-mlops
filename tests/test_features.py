import numpy as np
import pandas as pd

from edu_mlops.features import add_features, build_preprocessor, clean_columns, snake


def test_snake_case_handles_uci_names():
    assert snake("Curricular units 1st sem (approved)") == "curricular_units_1st_sem_approved"
    assert snake("Mother's qualification") == "mothers_qualification"
    assert snake("Daytime/evening attendance\t") == "daytime_evening_attendance"


def test_clean_columns_is_idempotent(raw_data):
    once = clean_columns(raw_data)
    assert list(clean_columns(once).columns) == list(once.columns)
    assert "target" in once.columns


def test_success_rate_bounded_and_no_division_by_zero():
    df = pd.DataFrame({
        "curricular_units_1st_sem_enrolled": [0, 5, 4],
        "curricular_units_1st_sem_approved": [0, 5, 2],
        "curricular_units_2nd_sem_enrolled": [0, 0, 6],
        "curricular_units_2nd_sem_approved": [0, 0, 3],
        "curricular_units_1st_sem_grade": [0.0, 14.0, 11.0],
        "curricular_units_2nd_sem_grade": [0.0, 0.0, 12.0],
    })
    out = add_features(df)
    assert out["success_rate_1st_sem"].tolist() == [0.0, 1.0, 0.5]
    assert out["success_rate_2nd_sem"].between(0, 1).all()
    assert not out.isna().any().any()
    assert np.isclose(out.loc[2, "grade_evolution"], 1.0)


def test_preprocessor_outputs_finite_matrix(raw_data):
    X = add_features(clean_columns(raw_data)).drop(columns="target")
    Xt = build_preprocessor(X).fit_transform(X)
    assert Xt.shape[0] == len(X)
    assert np.isfinite(Xt).all()
