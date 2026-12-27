"""Explications extractives des prédictions TF-IDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.ml.baseline_criticite import construire_feature, predict_criticite


def _valeurs_shap(
    classifieur: Any,
    vecteur: Any,
    index_classe: int,
) -> np.ndarray | None:
    """Tente une explication SHAP et laisse le repli linéaire gérer les incompatibilités."""
    try:
        import shap
    except ImportError:
        return None

    try:
        base = np.zeros((1, vecteur.shape[1]), dtype=float)
        if hasattr(classifieur, "coef_"):
            explainer = shap.LinearExplainer(classifieur, base)
        elif hasattr(classifieur, "feature_importances_"):
            explainer = shap.TreeExplainer(classifieur)
        else:
            return None
        valeurs = explainer.shap_values(vecteur.toarray())
        if isinstance(valeurs, list):
            return np.asarray(valeurs[index_classe][0], dtype=float)
        tableau = np.asarray(valeurs, dtype=float)
        if tableau.ndim == 3:
            return tableau[0, :, index_classe]
        if tableau.ndim == 2:
            return tableau[0]
        return None
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
        return None


def explain_tfidf_prediction(
    model_path: str | Path,
    record: dict[str, Any],
    top_k: int = 5,
    *,
    use_shap: bool = False,
) -> dict[str, Any]:
    """Retourne les termes qui soutiennent ou diminuent la classe prédite."""
    if top_k < 0:
        raise ValueError("top_k ne peut pas être négatif.")
    artefact: Any
    import joblib

    artefact = joblib.load(model_path)
    if not isinstance(artefact, dict) or "pipeline" not in artefact:
        raise ValueError("Le fichier modèle doit contenir un pipeline TF-IDF sérialisé.")
    pipeline = artefact["pipeline"]
    classifieur = pipeline.named_steps.get("classifieur")
    vectoriseur = pipeline.named_steps.get("tfidf")
    if classifieur is None or vectoriseur is None:
        raise ValueError("Le pipeline doit exposer « tfidf » et « classifieur ».")

    prediction = predict_criticite(model_path, [record])[0]
    classe_predite = str(prediction["criticite"])
    classes: Sequence[str] = artefact.get("classes", ())
    if classe_predite not in classes:
        raise ValueError("La classe prédite est absente du modèle sérialisé.")
    vecteur = vectoriseur.transform([construire_feature(record)])
    noms_termes = vectoriseur.get_feature_names_out()
    classes_estimateur = list(classifieur.classes_)
    encodeur = artefact.get("encodeur")
    cible_estimateur: Any = classe_predite
    if encodeur is not None:
        cible_estimateur = int(encodeur.transform([classe_predite])[0])
    index_estimateur = classes_estimateur.index(cible_estimateur)

    contributions: np.ndarray | None = None
    methode = "tfidf_coef_x_tfidf"
    if use_shap:
        contributions = _valeurs_shap(classifieur, vecteur, index_estimateur)
        if contributions is not None:
            methode = "shap"

    if contributions is None and hasattr(classifieur, "coef_"):
        coefficients = np.asarray(classifieur.coef_, dtype=float)
        if coefficients.shape[0] == 1:
            signe = 1.0 if cible_estimateur == classes_estimateur[-1] else -1.0
            contributions = signe * coefficients[0] * vecteur.toarray()[0]
        else:
            contributions = coefficients[index_estimateur] * vecteur.toarray()[0]
        if use_shap:
            methode = "tfidf_linear_fallback"
    elif contributions is None and hasattr(classifieur, "feature_importances_"):
        valeurs = np.asarray(classifieur.feature_importances_, dtype=float)
        contributions = valeurs * vecteur.toarray()[0]
        methode = "tfidf_importance_fallback"
    elif contributions is None:
        raise ValueError("Le classifieur ne fournit pas de contribution exploitable.")

    indices_actifs = np.flatnonzero(vecteur.toarray()[0])
    termes = [
        (str(noms_termes[index]), float(contributions[index]))
        for index in indices_actifs
        if contributions[index] != 0
    ]
    positifs = sorted(
        (item for item in termes if item[1] > 0),
        key=lambda item: (-item[1], item[0]),
    )[:top_k]
    negatifs = sorted(
        (item for item in termes if item[1] < 0),
        key=lambda item: (item[1], item[0]),
    )[:top_k]
    return {
        "methode": methode,
        "classe_predite": classe_predite,
        "mots_pour": [
            {"terme": terme, "contribution": contribution}
            for terme, contribution in positifs
        ],
        "mots_contre": [
            {"terme": terme, "contribution": contribution}
            for terme, contribution in negatifs
        ],
    }
