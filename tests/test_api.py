import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(trained):
    from api.main import Student, app

    c = TestClient(app)
    c.example = Student.model_config["json_schema_extra"]["example"]
    return c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert set(body["classes"]) == {"Dropout", "Enrolled", "Graduate"}


def test_predict_single(client):
    r = client.post("/predict", json=client.example)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in {"Dropout", "Enrolled", "Graduate"}
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_predict_batch(client):
    weak = {**client.example, "curricular_units_1st_sem_approved": 0,
            "curricular_units_2nd_sem_approved": 0, "tuition_fees_up_to_date": 0}
    r = client.post("/predict/batch", json=[client.example, weak])
    assert r.status_code == 200
    good, bad = r.json()
    assert bad["probabilities"]["Dropout"] > good["probabilities"]["Dropout"]


def test_predict_rejects_invalid_age(client):
    assert client.post("/predict", json={**client.example, "age_at_enrollment": 5}).status_code == 422


def test_predict_rejects_missing_feature(client):
    partial = {k: v for k, v in client.example.items() if k != "gdp"}
    assert client.post("/predict", json=partial).status_code == 422
