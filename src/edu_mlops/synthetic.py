"""Jeu synthétique au même schéma que le CSV UCI — utilisé par les tests et la CI
(aucun accès réseau nécessaire). Ne sert PAS à entraîner le vrai modèle."""
from __future__ import annotations

import numpy as np
import pandas as pd

UCI_COLUMNS = [
    "Marital status", "Application mode", "Application order", "Course",
    "Daytime/evening attendance\t", "Previous qualification", "Previous qualification (grade)",
    "Nacionality", "Mother's qualification", "Father's qualification", "Mother's occupation",
    "Father's occupation", "Admission grade", "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder", "Age at enrollment", "International",
    "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate", "Inflation rate", "GDP", "Target",
]


def make_synthetic(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = rng.choice(["Dropout", "Enrolled", "Graduate"], size=n, p=[0.32, 0.18, 0.50])
    skill = np.select([target == "Dropout", target == "Enrolled"], [0.35, 0.6], 0.85)
    df = pd.DataFrame({
        "Marital status": rng.choice([1, 2, 4], n),
        "Application mode": rng.choice([1, 17, 39, 43], n),
        "Application order": rng.integers(0, 7, n),
        "Course": rng.choice([33, 171, 9119, 9147, 9238, 9500], n),
        "Daytime/evening attendance\t": rng.choice([0, 1], n, p=[0.1, 0.9]),
        "Previous qualification": rng.choice([1, 3, 19, 39], n),
        "Previous qualification (grade)": rng.normal(132, 13, n).round(1),
        "Nacionality": rng.choice([1, 41, 26], n, p=[0.95, 0.03, 0.02]),
        "Mother's qualification": rng.choice([1, 19, 37, 38], n),
        "Father's qualification": rng.choice([1, 19, 37, 38], n),
        "Mother's occupation": rng.choice([4, 5, 9, 10], n),
        "Father's occupation": rng.choice([4, 5, 7, 9], n),
        "Admission grade": rng.normal(127, 14, n).round(1),
        "Displaced": rng.integers(0, 2, n),
        "Educational special needs": rng.choice([0, 1], n, p=[0.99, 0.01]),
        "Debtor": (rng.random(n) < 0.25 - 0.15 * skill).astype(int),
        "Tuition fees up to date": (rng.random(n) < 0.6 + 0.4 * skill).astype(int),
        "Gender": rng.integers(0, 2, n),
        "Scholarship holder": rng.integers(0, 2, n),
        "Age at enrollment": rng.integers(17, 45, n),
        "International": rng.choice([0, 1], n, p=[0.97, 0.03]),
        "Unemployment rate": rng.choice([7.6, 9.4, 10.8, 12.4, 15.5], n),
        "Inflation rate": rng.choice([-0.8, 0.3, 1.4, 2.8], n),
        "GDP": rng.choice([-3.12, 0.32, 1.74, 2.02], n),
        "Target": target,
    })
    for sem in ("1st", "2nd"):
        enrolled = rng.integers(0, 9, n)
        approved = rng.binomial(enrolled, skill)
        df[f"Curricular units {sem} sem (credited)"] = rng.integers(0, 3, n)
        df[f"Curricular units {sem} sem (enrolled)"] = enrolled
        df[f"Curricular units {sem} sem (evaluations)"] = enrolled + rng.integers(0, 5, n)
        df[f"Curricular units {sem} sem (approved)"] = approved
        df[f"Curricular units {sem} sem (grade)"] = np.where(
            approved > 0, rng.normal(10 + 4 * skill, 1.2, n), 0).round(2)
        df[f"Curricular units {sem} sem (without evaluations)"] = rng.integers(0, 2, n)
    return df[UCI_COLUMNS]
