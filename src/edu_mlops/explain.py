"""Étape 5 — Explicabilité globale (SHAP) et locale (LIME).

Usage : python -m edu_mlops.explain
- SHAP : importance moyenne |valeur SHAP| par variable pour la classe « Dropout ».
- LIME : explication d'une prédiction individuelle, exportée en HTML.
"""
from __future__ import annotations

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from edu_mlops.config import load_params, path
from edu_mlops.train import load_split

matplotlib.use("Agg")  # rendu sans écran (serveur, CI, Docker)

CLASS_OF_INTEREST = "Dropout"


def feature_names(prep) -> list[str]:
    return [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]


def shap_values_for(clf, Xt_bg: np.ndarray, Xt_ex: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choisit l'explainer SHAP adapté au modèle (arbres, linéaire, ou générique)."""
    try:
        if hasattr(clf, "estimators_") or hasattr(clf, "tree_"):
            # mode « tree_path_dependent » : exact et rapide, pas besoin de fond
            sv = shap.TreeExplainer(clf).shap_values(Xt_ex, check_additivity=False)
            return np.asarray(sv), Xt_ex
        if hasattr(clf, "coef_"):
            return np.asarray(shap.LinearExplainer(clf, Xt_bg).shap_values(Xt_ex)), Xt_ex
    except Exception as exc:  # ex. GradientBoosting multiclasse non supporté par TreeExplainer
        print(f"[explain] explainer spécifique indisponible ({exc}) → explainer générique")
    Xt_ex = Xt_ex[:100]  # l'explainer générique est plus lent
    masker = shap.maskers.Independent(Xt_bg, max_samples=100)
    return shap.Explainer(clf.predict_proba, masker)(Xt_ex).values, Xt_ex


def explain(n_background: int = 200, n_explain: int = 300) -> pd.DataFrame:
    params = load_params()
    pipe = joblib.load(path(params["paths"]["model"]))
    X_train, _, X_test, _ = load_split()
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    names = feature_names(prep)
    cls_idx = list(clf.classes_).index(CLASS_OF_INTEREST)

    # ---------- SHAP (global) ----------
    Xt_bg = prep.transform(X_train.sample(min(n_background, len(X_train)), random_state=0))
    Xt_ex = prep.transform(X_test.head(n_explain))
    sv, Xt_ex = shap_values_for(clf, Xt_bg, Xt_ex)
    # Formats possibles : (n, f, classes) ou (classes, n, f)
    sv_cls = sv[..., cls_idx] if sv.shape[-1] == len(clf.classes_) else sv[cls_idx]

    importance = (
        pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv_cls).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(path(params["paths"]["shap_importance"]), index=False)

    shap.summary_plot(sv_cls, Xt_ex, feature_names=names, max_display=15, show=False)
    plt.title(f"SHAP — contribution à la classe « {CLASS_OF_INTEREST} »")
    plt.tight_layout()
    plt.savefig(path(params["paths"]["shap_summary"]), dpi=120, bbox_inches="tight")
    plt.close()

    # ---------- LIME (local) ----------
    lime_exp = LimeTabularExplainer(
        training_data=prep.transform(X_train),
        feature_names=names,
        class_names=list(clf.classes_),
        mode="classification",
        discretize_continuous=True,
        random_state=0,
    )
    exp = lime_exp.explain_instance(Xt_ex[0], clf.predict_proba, num_features=10,
                                    labels=(cls_idx,))
    exp.save_to_file(str(path(params["paths"]["lime_example"])))

    print("[explain] Top 5 variables (SHAP, Dropout) :")
    print(importance.head(5).to_string(index=False))
    return importance


if __name__ == "__main__":
    explain()
