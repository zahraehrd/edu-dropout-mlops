# EduDropout — MLOps de prédiction de l'abandon scolaire

Prédit si un étudiant de l'enseignement supérieur va **abandonner** (`Dropout`), **rester inscrit**
(`Enrolled`) ou **être diplômé** (`Graduate`), à partir du jeu UCI
[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
(4 424 étudiants, 36 variables, licence CC BY 4.0).

| Brique | Outil |
| --- | --- |
| Données | Pandas, NumPy, DVC |
| Modèles | Scikit-learn, FLAML (AutoML) |
| Explicabilité | SHAP, LIME |
| Suivi d'expériences | MLflow (SQLite) |
| Orchestration | Prefect |
| Exposition | FastAPI (REST), Streamlit (UI) |
| Déploiement | Docker, Kubernetes (kind) |
| Qualité | Pytest, Ruff, GitHub Actions |

## Démarrage rapide

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python -m edu_mlops.download                            # data/raw/students.csv
dvc init && dvc add data/raw/students.csv
dvc repro                                               # prepare → train → automl → explain
uvicorn api.main:app --port 8000                        # http://localhost:8000/docs
streamlit run app/streamlit_app.py                      # http://localhost:8501
pytest
```

Le guide d'exécution complet (étape par étape) décrit chaque commande et chaque fichier.

## Structure

```
src/edu_mlops/   download, prepare, features, train, automl, explain, predict, synthetic
api/             API REST FastAPI
app/             Interface Streamlit
flows/           Flux Prefect
tests/           Tests Pytest (données synthétiques)
docker/          Dockerfiles API et UI
k8s/             Manifests Kubernetes (kind-config.yaml à la racine)
.github/         Pipeline CI/CD
params.yaml      Tous les hyperparamètres et chemins
dvc.yaml         Pipeline DVC reproductible
```
