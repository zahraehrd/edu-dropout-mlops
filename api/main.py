"""API REST FastAPI — expose le modèle de prédiction d'abandon.

Lancement : uvicorn api.main:app --host 0.0.0.0 --port 8000
Documentation interactive : http://localhost:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from edu_mlops.predict import get_model, predict_records

app = FastAPI(
    title="EduDropout API",
    description="Prédit si un étudiant va abandonner (Dropout), rester inscrit (Enrolled) "
                "ou être diplômé (Graduate).",
    version="1.0.0",
)


class Student(BaseModel):
    """Profil d'un étudiant (noms de variables en snake_case)."""
    model_config = ConfigDict(extra="allow", json_schema_extra={"example": {
        "marital_status": 1, "application_mode": 17, "application_order": 1, "course": 9238,
        "daytime_evening_attendance": 1, "previous_qualification": 1,
        "previous_qualification_grade": 130.0, "nacionality": 1,
        "mothers_qualification": 19, "fathers_qualification": 38,
        "mothers_occupation": 5, "fathers_occupation": 9, "admission_grade": 127.3,
        "displaced": 1, "educational_special_needs": 0, "debtor": 0,
        "tuition_fees_up_to_date": 1, "gender": 0, "scholarship_holder": 0,
        "age_at_enrollment": 19, "international": 0,
        "curricular_units_1st_sem_credited": 0, "curricular_units_1st_sem_enrolled": 6,
        "curricular_units_1st_sem_evaluations": 7, "curricular_units_1st_sem_approved": 5,
        "curricular_units_1st_sem_grade": 12.5, "curricular_units_1st_sem_without_evaluations": 0,
        "curricular_units_2nd_sem_credited": 0, "curricular_units_2nd_sem_enrolled": 6,
        "curricular_units_2nd_sem_evaluations": 8, "curricular_units_2nd_sem_approved": 5,
        "curricular_units_2nd_sem_grade": 12.8, "curricular_units_2nd_sem_without_evaluations": 0,
        "unemployment_rate": 10.8, "inflation_rate": 1.4, "gdp": 1.74,
    }})

    age_at_enrollment: int = Field(..., ge=15, le=80)
    curricular_units_1st_sem_enrolled: int = Field(..., ge=0)
    curricular_units_1st_sem_approved: int = Field(..., ge=0)
    curricular_units_2nd_sem_enrolled: int = Field(..., ge=0)
    curricular_units_2nd_sem_approved: int = Field(..., ge=0)
    tuition_fees_up_to_date: int = Field(..., ge=0, le=1)


class Prediction(BaseModel):
    prediction: str
    probabilities: dict[str, float]


@app.get("/health")
def health() -> dict:
    try:
        model = get_model()
        return {"status": "ok", "model_loaded": True, "classes": list(model.classes_)}
    except (OSError, ValueError) as exc:  # modèle absent ou illisible
        return {"status": "degraded", "model_loaded": False, "error": str(exc)}


@app.post("/predict", response_model=Prediction)
def predict(student: Student) -> Prediction:
    try:
        return Prediction(**predict_records([student.model_dump()])[0])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(students: list[Student]) -> list[Prediction]:
    try:
        return [Prediction(**r) for r in predict_records([s.model_dump() for s in students])]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
