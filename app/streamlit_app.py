"""Interface Streamlit — saisie d'un profil étudiant, prédiction via l'API, explications.

Lancement : streamlit run app/streamlit_app.py
Variable d'environnement : API_URL (défaut http://localhost:8000)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from edu_mlops.features import clean_columns, read_csv_auto

API_URL = os.getenv("API_URL", "http://localhost:8000")
ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "marital_status": 1, "application_mode": 17, "application_order": 1, "course": 9238,
    "daytime_evening_attendance": 1, "previous_qualification": 1,
    "previous_qualification_grade": 130.0, "nacionality": 1, "mothers_qualification": 19,
    "fathers_qualification": 38, "mothers_occupation": 5, "fathers_occupation": 9,
    "admission_grade": 127.3, "displaced": 1, "educational_special_needs": 0, "debtor": 0,
    "tuition_fees_up_to_date": 1, "gender": 0, "scholarship_holder": 0, "age_at_enrollment": 19,
    "international": 0, "curricular_units_1st_sem_credited": 0,
    "curricular_units_1st_sem_enrolled": 6, "curricular_units_1st_sem_evaluations": 7,
    "curricular_units_1st_sem_approved": 5, "curricular_units_1st_sem_grade": 12.5,
    "curricular_units_1st_sem_without_evaluations": 0, "curricular_units_2nd_sem_credited": 0,
    "curricular_units_2nd_sem_enrolled": 6, "curricular_units_2nd_sem_evaluations": 8,
    "curricular_units_2nd_sem_approved": 5, "curricular_units_2nd_sem_grade": 12.8,
    "curricular_units_2nd_sem_without_evaluations": 0, "unemployment_rate": 10.8,
    "inflation_rate": 1.4, "gdp": 1.74,
}
COLORS = {"Dropout": "#d62728", "Enrolled": "#ff7f0e", "Graduate": "#2ca02c"}


def call_api(payload: list[dict]) -> list[dict]:
    r = requests.post(f"{API_URL}/predict/batch", json=payload, timeout=30)
    r.raise_for_status()
    return r.json()


st.set_page_config(page_title="EduDropout", page_icon="🎓", layout="wide")
st.title("🎓 EduDropout — prédiction de l'abandon scolaire")
st.caption(f"API : {API_URL}")

tab_single, tab_batch, tab_model = st.tabs(["Un étudiant", "Fichier CSV", "Modèle & explicabilité"])

with tab_single:
    c1, c2, c3 = st.columns(3)
    s = dict(DEFAULTS)
    with c1:
        st.subheader("Profil")
        s["age_at_enrollment"] = st.slider("Âge à l'inscription", 17, 70, 19)
        s["gender"] = st.radio("Genre", [0, 1], format_func=lambda v: "Femme" if v == 0 else "Homme",
                               horizontal=True)
        s["scholarship_holder"] = int(st.checkbox("Boursier"))
        s["displaced"] = int(st.checkbox("Déplacé (hors domicile)", value=True))
        s["admission_grade"] = st.slider("Note d'admission", 95.0, 190.0, 127.3)
    with c2:
        st.subheader("Situation financière")
        s["tuition_fees_up_to_date"] = int(st.checkbox("Frais de scolarité à jour", value=True))
        s["debtor"] = int(st.checkbox("Débiteur"))
        s["unemployment_rate"] = st.slider("Taux de chômage (%)", 7.0, 17.0, 10.8)
    with c3:
        st.subheader("Résultats académiques")
        for sem, label in (("1st", "S1"), ("2nd", "S2")):
            enr = st.number_input(f"{label} — UE inscrites", 0, 26, 6, key=f"e{sem}")
            app = st.number_input(f"{label} — UE validées", 0, 26, 5, key=f"a{sem}")
            grd = st.slider(f"{label} — moyenne /20", 0.0, 20.0, 12.5, key=f"g{sem}")
            s[f"curricular_units_{sem}_sem_enrolled"] = enr
            s[f"curricular_units_{sem}_sem_approved"] = min(app, enr)
            s[f"curricular_units_{sem}_sem_evaluations"] = max(enr, app)
            s[f"curricular_units_{sem}_sem_grade"] = grd

    if st.button("Prédire", type="primary"):
        try:
            res = call_api([s])[0]
            pred = res["prediction"]
            st.markdown(f"### Prédiction : <span style='color:{COLORS[pred]}'>{pred}</span>",
                        unsafe_allow_html=True)
            st.bar_chart(pd.Series(res["probabilities"], name="probabilité"))
            if pred == "Dropout":
                st.warning("Risque d'abandon élevé : un suivi pédagogique est recommandé.")
        except requests.RequestException as exc:
            st.error(f"API injoignable ({exc}). Lance d'abord : uvicorn api.main:app --port 8000")

with tab_batch:
    st.write("Charge un CSV au format UCI (séparateur `;` ou `,`) pour prédire plusieurs étudiants.")
    up = st.file_uploader("Fichier CSV", type="csv")
    if up is not None:
        df = clean_columns(read_csv_auto(up))  # noms UCI → snake_case attendus par l'API
        df = df.drop(columns=["target"], errors="ignore")
        try:
            preds = call_api(json.loads(df.to_json(orient="records")))
            df.insert(0, "prediction", [p["prediction"] for p in preds])
            df.insert(1, "p_dropout", [p["probabilities"]["Dropout"] for p in preds])
            st.dataframe(df.sort_values("p_dropout", ascending=False), width="stretch")
            st.download_button("Télécharger les prédictions", df.to_csv(index=False),
                               "predictions.csv", "text/csv")
        except requests.RequestException as exc:
            st.error(f"Erreur API : {exc}")

with tab_model:
    metrics_file = ROOT / "reports/metrics.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text())
        a, b, c = st.columns(3)
        a.metric("Modèle", m["model"])
        b.metric("Accuracy (test)", m["accuracy"])
        c.metric("F1-macro (test)", m["f1_macro"])
    for img, title in (("reports/confusion_matrix.png", "Matrice de confusion"),
                       ("reports/shap_summary.png", "SHAP — variables qui poussent vers l'abandon")):
        if (ROOT / img).exists():
            st.subheader(title)
            st.image(str(ROOT / img))
    lime_file = ROOT / "reports/lime_example.html"
    if lime_file.exists():
        st.subheader("LIME — explication d'un étudiant")
        st.iframe(lime_file.read_text(encoding="utf-8"), height=420)  # fichier généré par nous
