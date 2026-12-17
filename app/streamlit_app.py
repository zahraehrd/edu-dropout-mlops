"""EduDropout — interface Streamlit de prédiction du risque d'abandon scolaire.

Lancement : streamlit run app/streamlit_app.py
Variable d'environnement : API_URL (défaut http://localhost:8000)
L'interface n'embarque pas le modèle : toutes les prédictions passent par l'API REST.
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
REPORTS = ROOT / "reports"

# Valeurs par défaut des variables non exposées dans le formulaire (profil « médian »)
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

FEATURE_LABELS = {
    "success_rate_1st_sem": "Taux de réussite S1", "success_rate_2nd_sem": "Taux de réussite S2",
    "mean_grade": "Moyenne S1-S2", "grade_evolution": "Évolution de la moyenne S1 → S2",
    "curricular_units_1st_sem_grade": "Moyenne S1", "curricular_units_2nd_sem_grade": "Moyenne S2",
    "curricular_units_1st_sem_approved": "UE validées S1",
    "curricular_units_2nd_sem_approved": "UE validées S2",
    "curricular_units_1st_sem_enrolled": "UE inscrites S1",
    "curricular_units_2nd_sem_enrolled": "UE inscrites S2",
    "curricular_units_1st_sem_evaluations": "Évaluations S1",
    "curricular_units_2nd_sem_evaluations": "Évaluations S2",
    "tuition_fees_up_to_date": "Frais de scolarité à jour", "debtor": "Débiteur",
    "scholarship_holder": "Boursier", "admission_grade": "Note d'admission",
    "previous_qualification_grade": "Note du diplôme précédent",
    "age_at_enrollment": "Âge à l'inscription", "gender": "Genre",
    "unemployment_rate": "Taux de chômage", "displaced": "Logement hors domicile",
}

LABELS_FR = {"Dropout": "Abandon", "Enrolled": "Toujours inscrit", "Graduate": "Diplômé"}
COLORS = {"Dropout": "#C0392B", "Enrolled": "#D68910", "Graduate": "#1E8449"}
RISK_LEVELS = [  # (seuil de probabilité d'abandon, libellé, couleur, recommandation)
    (0.60, "Risque élevé", "#C0392B",
     "Entretien individuel rapide avec le référent pédagogique, plan de remédiation "
     "sur les UE non validées et vérification de la situation financière."),
    (0.30, "Risque modéré", "#D68910",
     "Suivi rapproché : point d'étape en milieu de semestre et orientation vers le tutorat."),
    (0.00, "Risque faible", "#1E8449",
     "Aucune action spécifique : suivi pédagogique habituel."),
]

CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(120deg, #1F4E79 0%, #2E75B6 100%); color: #fff;
       border-radius: 14px; padding: 1.6rem 2rem; margin-bottom: 1.4rem;}
.hero h1 {color: #fff; font-size: 1.9rem; margin: 0 0 .3rem 0;}
.hero p {color: #DCE8F5; margin: 0; font-size: 1rem;}
.kpi {background: #fff; border: 1px solid #E3E8EF; border-radius: 12px; padding: .9rem 1.1rem;}
.kpi .label {color: #5B6878; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em;}
.kpi .value {color: #1B2430; font-size: 1.6rem; font-weight: 650; margin-top: .15rem;}
.kpi .hint {color: #8A96A6; font-size: .78rem;}
.result {border-radius: 12px; padding: 1.2rem 1.4rem; color: #fff; margin-bottom: .8rem;}
.result .tag {font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; opacity: .9;}
.result .main {font-size: 1.7rem; font-weight: 700; margin: .1rem 0 .3rem 0;}
.prob-row {display: flex; align-items: center; gap: .7rem; margin: .45rem 0;}
.prob-row .name {width: 130px; font-size: .9rem; color: #1B2430;}
.prob-row .bar {flex: 1; background: #EDF1F6; border-radius: 6px; height: 12px; overflow: hidden;}
.prob-row .fill {height: 100%; border-radius: 6px;}
.prob-row .pct {width: 52px; text-align: right; font-weight: 600; font-size: .9rem;}
.status {display: inline-block; padding: .2rem .6rem; border-radius: 999px; font-size: .8rem;
         font-weight: 600;}
.muted {color: #5B6878; font-size: .9rem;}
</style>
"""


# ---------------------------------------------------------------- utilitaires
@st.cache_data(ttl=15, show_spinner=False)
def api_health() -> dict:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.json()
    except requests.RequestException as exc:
        return {"status": "down", "error": str(exc)}


def call_api(payload: list[dict]) -> list[dict]:
    r = requests.post(f"{API_URL}/predict/batch", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict | None:
    f = REPORTS / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def risk_level(p_dropout: float) -> tuple[str, str, str]:
    for threshold, label, color, advice in RISK_LEVELS:
        if p_dropout >= threshold:
            return label, color, advice
    return RISK_LEVELS[-1][1:]


def kpi(col, label: str, value: str, hint: str = "") -> None:
    col.markdown(f"<div class='kpi'><div class='label'>{label}</div>"
                 f"<div class='value'>{value}</div><div class='hint'>{hint}</div></div>",
                 unsafe_allow_html=True)


def prob_bars(probas: dict[str, float]) -> str:
    rows = []
    for cls in ("Dropout", "Enrolled", "Graduate"):
        p = probas.get(cls, 0.0)
        rows.append(
            f"<div class='prob-row'><div class='name'>{LABELS_FR[cls]}</div>"
            f"<div class='bar'><div class='fill' style='width:{p * 100:.1f}%;"
            f"background:{COLORS[cls]}'></div></div>"
            f"<div class='pct'>{p:.0%}</div></div>")
    return "".join(rows)


# ---------------------------------------------------------------- mise en page
st.set_page_config(page_title="EduDropout — Risque d'abandon", page_icon=":material/school:",
                   layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

health = api_health()
metrics = load_json("metrics.json")
profile = load_json("data_profile.json")

with st.sidebar:
    st.markdown("### :material/school: EduDropout")
    st.caption("Détection précoce du risque d'abandon dans l'enseignement supérieur")
    st.divider()
    st.markdown("**État du service**")
    if health.get("status") == "ok":
        st.markdown("<span class='status' style='background:#E3F4EA;color:#1E8449'>"
                    "● API opérationnelle</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='status' style='background:#FBE9E7;color:#C0392B'>"
                    "● API indisponible</span>", unsafe_allow_html=True)
        st.caption("Lance l'API : `uvicorn api.main:app --port 8000`")
    st.caption(f"Point d'accès : `{API_URL}`")
    if metrics:
        st.divider()
        st.markdown("**Modèle en service**")
        st.markdown(f"<span class='muted'>{metrics['model'].replace('_', ' ').title()}</span>",
                    unsafe_allow_html=True)
        st.caption(f"F1-macro test : {metrics['f1_macro']:.3f}")
    st.divider()
    st.caption("Données : UCI « Predict Students' Dropout and Academic Success » (CC BY 4.0)")

st.markdown(
    "<div class='hero'><h1>Prédiction du risque d'abandon scolaire</h1>"
    "<p>Estimez, à partir du profil et des résultats de première année, la probabilité qu'un "
    "étudiant abandonne, reste inscrit ou obtienne son diplôme.</p></div>",
    unsafe_allow_html=True)

if metrics:
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Accuracy", f"{metrics['accuracy']:.1%}", "jeu de test")
    kpi(c2, "F1-macro", f"{metrics['f1_macro']:.3f}", "métrique principale")
    kpi(c3, "F1 abandon", f"{metrics['f1_dropout']:.3f}", "classe d'intérêt")
    n = profile["rows_after_dedup"] if profile else "—"
    kpi(c4, "Étudiants", f"{n:,}".replace(",", " ") if profile else n, "données d'entraînement")
    st.write("")

tab_single, tab_batch, tab_model, tab_about = st.tabs([
    ":material/person: Prédiction individuelle",
    ":material/groups: Analyse d'une promotion",
    ":material/insights: Modèle & explicabilité",
    ":material/info: À propos",
])

# ------------------------------------------------------- prédiction individuelle
with tab_single:
    form_col, result_col = st.columns([3, 2], gap="large")

    with form_col, st.form("student_form", border=False):
        s = dict(DEFAULTS)
        with st.container(border=True):
            st.markdown("##### :material/badge: Profil de l'étudiant")
            a, b, c = st.columns(3)
            s["age_at_enrollment"] = a.number_input("Âge à l'inscription", 17, 70, 19)
            s["gender"] = b.selectbox("Genre", [0, 1],
                                      format_func=lambda v: "Femme" if v == 0 else "Homme")
            s["admission_grade"] = c.number_input("Note d'admission (/200)", 95.0, 190.0,
                                                  127.3, step=0.5)
            a, b = st.columns(2)
            s["displaced"] = int(a.toggle("Logement hors du domicile familial", value=True))
            s["scholarship_holder"] = int(b.toggle("Boursier"))

        with st.container(border=True):
            st.markdown("##### :material/account_balance_wallet: Situation financière")
            a, b, c = st.columns(3, vertical_alignment="bottom")
            s["tuition_fees_up_to_date"] = int(a.toggle("Frais à jour", value=True))
            s["debtor"] = int(b.toggle("Débiteur"))
            s["unemployment_rate"] = c.number_input("Taux de chômage (%)", 7.0, 17.0, 10.8,
                                                    step=0.1)

        with st.container(border=True):
            st.markdown("##### :material/menu_book: Parcours académique de première année")
            for sem, label in (("1st", "Semestre 1"), ("2nd", "Semestre 2")):
                st.markdown(f"<span class='muted'>{label}</span>", unsafe_allow_html=True)
                a, b, c = st.columns(3)
                enr = a.number_input("UE inscrites", 0, 26, 6, key=f"e{sem}")
                app = b.number_input("UE validées", 0, 26, 5, key=f"a{sem}")
                grd = c.number_input("Moyenne (/20)", 0.0, 20.0, 12.5, step=0.1, key=f"g{sem}")
                s[f"curricular_units_{sem}_sem_enrolled"] = enr
                s[f"curricular_units_{sem}_sem_approved"] = min(app, enr)
                s[f"curricular_units_{sem}_sem_evaluations"] = max(enr, app)
                s[f"curricular_units_{sem}_sem_grade"] = grd

        submitted = st.form_submit_button("Évaluer le risque", type="primary",
                                          icon=":material/analytics:", width="stretch")

    with result_col:
        st.markdown("##### Résultat")
        if not submitted:
            st.info("Renseigne le profil puis clique sur **Évaluer le risque**.",
                    icon=":material/arrow_back:")
        else:
            try:
                res = call_api([s])[0]
                probas = res["probabilities"]
                level, color, advice = risk_level(probas["Dropout"])
                st.markdown(
                    f"<div class='result' style='background:{color}'>"
                    f"<div class='tag'>Niveau de risque d'abandon</div>"
                    f"<div class='main'>{level}</div>"
                    f"<div>Probabilité d'abandon : <b>{probas['Dropout']:.0%}</b> · "
                    f"Issue la plus probable : <b>{LABELS_FR[res['prediction']]}</b></div></div>",
                    unsafe_allow_html=True)
                with st.container(border=True):
                    st.markdown("**Probabilités par issue**")
                    st.markdown(prob_bars(probas), unsafe_allow_html=True)
                with st.container(border=True):
                    st.markdown("**Action recommandée**")
                    st.write(advice)
                rate1 = s["curricular_units_1st_sem_approved"] / max(
                    s["curricular_units_1st_sem_enrolled"], 1)
                rate2 = s["curricular_units_2nd_sem_approved"] / max(
                    s["curricular_units_2nd_sem_enrolled"], 1)
                a, b = st.columns(2)
                a.metric("Réussite S1", f"{rate1:.0%}")
                b.metric("Réussite S2", f"{rate2:.0%}", f"{(rate2 - rate1) * 100:+.0f} pts")
            except requests.RequestException as exc:
                st.error(f"L'API ne répond pas ({exc}).", icon=":material/error:")

# ------------------------------------------------------------ analyse par lot
with tab_batch:
    st.markdown("Charge un fichier CSV au format UCI (séparateur `;` ou `,`) pour classer "
                "toute une promotion par niveau de risque.")
    up = st.file_uploader("Fichier CSV des étudiants", type="csv", label_visibility="collapsed")
    if up is None:
        st.caption("Exemple : `data/processed/test.csv` (885 étudiants).")
    else:
        df = clean_columns(read_csv_auto(up))  # noms UCI → snake_case attendus par l'API
        truth = df.pop("target") if "target" in df.columns else None
        try:
            with st.spinner("Prédiction en cours…"):
                preds = call_api(json.loads(df.to_json(orient="records")))
        except requests.RequestException as exc:
            st.error(f"Erreur API : {exc}", icon=":material/error:")
            st.stop()

        out = pd.DataFrame({
            "Étudiant": range(1, len(df) + 1),
            "Prédiction": [LABELS_FR[p["prediction"]] for p in preds],
            "P(abandon)": [p["probabilities"]["Dropout"] for p in preds],
            "Niveau de risque": [risk_level(p["probabilities"]["Dropout"])[0] for p in preds],
            "Âge": df.get("age_at_enrollment"),
            "UE validées S1": df.get("curricular_units_1st_sem_approved"),
            "UE validées S2": df.get("curricular_units_2nd_sem_approved"),
            "Frais à jour": df.get("tuition_fees_up_to_date").map({1: "Oui", 0: "Non"}),
        })
        if truth is not None:
            out["Issue réelle"] = truth.map(LABELS_FR).values

        counts = out["Niveau de risque"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        kpi(c1, "Étudiants analysés", f"{len(out)}")
        kpi(c2, "Risque élevé", f"{counts.get('Risque élevé', 0)}",
            f"{counts.get('Risque élevé', 0) / len(out):.0%} de la promotion")
        kpi(c3, "Risque modéré", f"{counts.get('Risque modéré', 0)}")
        kpi(c4, "Risque faible", f"{counts.get('Risque faible', 0)}")
        st.write("")

        left, right = st.columns([1, 2], gap="large")
        with left, st.container(border=True):
            st.markdown("**Répartition des prédictions**")
            dist = out["Prédiction"].value_counts().reindex(LABELS_FR.values(), fill_value=0)
            st.bar_chart(dist, color="#2E75B6", height=300, horizontal=True)
        with right, st.container(border=True):
            st.markdown("**Étudiants à suivre en priorité**")
            st.dataframe(
                out.sort_values("P(abandon)", ascending=False),
                hide_index=True, width="stretch", height=300,
                column_config={"P(abandon)": st.column_config.ProgressColumn(
                    "P(abandon)", format="percent", min_value=0.0, max_value=1.0)},
            )
        st.download_button("Télécharger les prédictions (CSV)", out.to_csv(index=False),
                           "predictions_edudropout.csv", "text/csv",
                           icon=":material/download:")

# ------------------------------------------------------- modèle & explicabilité
with tab_model:
    if not metrics:
        st.warning("Aucun rapport trouvé : lance `dvc repro` pour entraîner le modèle.")
    else:
        left, right = st.columns(2, gap="large")
        with left, st.container(border=True):
            st.markdown("**Performances par classe (jeu de test)**")
            rep = metrics["classification_report"]
            table = pd.DataFrame([
                {"Classe": LABELS_FR[c], "Précision": rep[c]["precision"],
                 "Rappel": rep[c]["recall"], "F1": rep[c]["f1-score"],
                 "Effectif": int(rep[c]["support"])}
                for c in ("Dropout", "Enrolled", "Graduate")])
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.3f")
                                        for k in ("Précision", "Rappel", "F1")})
            st.markdown("**Comparaison des modèles (validation croisée)**")
            cv = (pd.Series(metrics["cv_f1_macro"], name="F1-macro").sort_values(ascending=False)
                  .rename_axis("Modèle").reset_index())
            cv["Modèle"] = cv["Modèle"].str.replace("_", " ").str.title()
            cv["Retenu"] = cv["Modèle"].eq(metrics["model"].replace("_", " ").title()).map(
                {True: "✓", False: ""})
            st.dataframe(cv, hide_index=True, width="stretch", column_config={
                "F1-macro": st.column_config.ProgressColumn(format="%.3f", min_value=0.0,
                                                            max_value=1.0)})
        with right, st.container(border=True):
            st.markdown("**Matrice de confusion**")
            if (REPORTS / "confusion_matrix.png").exists():
                st.image(str(REPORTS / "confusion_matrix.png"), width="stretch")

        shap_csv = REPORTS / "shap_importance.csv"
        left, right = st.columns(2, gap="large")
        with left, st.container(border=True):
            st.markdown("**Variables les plus influentes sur le risque d'abandon (SHAP)**")
            if shap_csv.exists():
                imp = pd.read_csv(shap_csv).head(10)
                imp["Variable"] = imp["feature"].map(
                    lambda f: FEATURE_LABELS.get(f, f.replace("_", " ").capitalize()))
                imp["Influence relative"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].max()
                st.dataframe(imp[["Variable", "Influence relative"]], hide_index=True,
                             width="stretch", height=390, column_config={
                                 "Influence relative": st.column_config.ProgressColumn(
                                     format="percent", min_value=0.0, max_value=1.0)})
                st.caption("100 % = variable la plus influente (moyenne des |valeurs SHAP|).")
        with right, st.container(border=True):
            st.markdown("**Effet de chaque variable, étudiant par étudiant (SHAP)**")
            if (REPORTS / "shap_summary.png").exists():
                st.image(str(REPORTS / "shap_summary.png"), width="stretch")

        lime_file = REPORTS / "lime_example.html"
        if lime_file.exists():
            with st.container(border=True):
                st.markdown("**Explication locale d'un étudiant (LIME)**")
                if st.toggle("Afficher l'explication LIME", key="show_lime"):
                    st.iframe(lime_file.read_text(encoding="utf-8"), height=420)  # généré par nous

        automl = load_json("automl_metrics.json")
        if automl and not automl.get("skipped"):
            st.caption(f"Référence AutoML (FLAML) : {automl['best_estimator']} — "
                       f"F1-macro test {automl['test_f1_macro']:.3f}")

# --------------------------------------------------------------------- à propos
with tab_about:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("""
#### Objectif
Repérer dès la fin de la première année les étudiants à risque d'abandon, pour déclencher
un accompagnement pédagogique avant qu'il ne soit trop tard.

#### Données
Jeu public UCI *Predict Students' Dropout and Academic Success* : 4 424 étudiants,
36 variables (profil, situation socio-économique, résultats des deux premiers semestres,
contexte macro-économique). Trois issues possibles : **abandon**, **toujours inscrit**,
**diplômé**.

#### Méthode
Pipeline Scikit-learn (prétraitement + forêt aléatoire pondérée), comparé à deux autres
modèles en validation croisée et à une recherche AutoML (FLAML). Métrique principale :
F1-macro, adaptée aux classes déséquilibrées.

#### Limites
Le modèle donne une **aide à la décision**, pas un verdict : une probabilité élevée doit
toujours être confirmée par un échange avec l'étudiant.
""")
    with right, st.container(border=True):
        st.markdown("**Chaîne MLOps**")
        st.dataframe(pd.DataFrame([
            ("Données & versioning", "Pandas, NumPy, DVC"),
            ("Modélisation", "Scikit-learn, FLAML"),
            ("Explicabilité", "SHAP, LIME"),
            ("Suivi d'expériences", "MLflow"),
            ("Orchestration", "Prefect"),
            ("Service", "FastAPI, Streamlit"),
            ("Déploiement", "Docker, Kubernetes (kind)"),
            ("Qualité", "Pytest, Ruff, GitHub Actions"),
        ], columns=["Étape", "Outils"]), hide_index=True, width="stretch")
