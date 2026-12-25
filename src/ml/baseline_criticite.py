"""Baseline reproductible de classification de la criticité CIR/CII."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

LOGGER = logging.getLogger(__name__)
CLASSES_CRITICITE = ("Critique", "Important", "Bruit")
_MOTIF_CHIFFRE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:%|€|euros?)?", re.IGNORECASE)
_MOTIF_DATE_ARTICLE = re.compile(
    r"\b(?:article\s+\d+(?:\s+(?:bis|ter|quater))?|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)


def construire_feature(record: dict[str, Any]) -> str:
    """Construit une représentation balisée à partir des textes source."""
    source = str(record.get("source") or "")
    avant = str(record.get("texte_avant") or "")
    apres = str(record.get("texte_apres") or "")
    chiffres_avant = _MOTIF_CHIFFRE.findall(avant)
    chiffres_apres = _MOTIF_CHIFFRE.findall(apres)
    references_avant = _MOTIF_DATE_ARTICLE.findall(avant)
    references_apres = _MOTIF_DATE_ARTICLE.findall(apres)
    return "\n".join(
        (
            f"SOURCE {source}",
            f"TEXTE_AVANT {avant}",
            f"TEXTE_APRES {apres}",
            f"CHANGEMENT_CHIFFRE {'oui' if chiffres_avant != chiffres_apres else 'non'}",
            f"LONGUEUR_DIFF {abs(len(apres) - len(avant))}",
            f"CHANGEMENT_DATE_ARTICLE "
            f"{'oui' if references_avant != references_apres else 'non'}",
        )
    )


def load_records(input_path: str | Path) -> list[dict[str, Any]]:
    """Charge un CSV annoté ou un JSON de changements."""
    chemin = Path(input_path)
    if chemin.suffix.lower() == ".csv":
        with chemin.open("r", encoding="utf-8-sig", newline="") as fichier:
            lignes: list[dict[str, Any]] = list(csv.DictReader(fichier))
    elif chemin.suffix.lower() == ".json":
        with chemin.open("r", encoding="utf-8") as fichier:
            donnees: Any = json.load(fichier)
        if isinstance(donnees, list):
            lignes = donnees
        elif isinstance(donnees, dict):
            lignes = donnees.get("exemples", donnees.get("changements", []))
        else:
            raise ValueError("Le JSON doit contenir une liste de changements.")
    else:
        raise ValueError("Le fichier d’entrée doit être un CSV ou un JSON.")

    if not isinstance(lignes, list) or not lignes:
        raise ValueError("Le jeu de données est vide ou mal formé.")
    resultats: list[dict[str, Any]] = []
    for index, ligne in enumerate(lignes):
        if not isinstance(ligne, dict):
            raise ValueError(f"La ligne {index} n’est pas un objet.")
        champs_absents = {
            "source",
            "texte_avant",
            "texte_apres",
            "criticite",
        } - ligne.keys()
        if champs_absents:
            raise ValueError(
                f"Champs absents à la ligne {index} : {sorted(champs_absents)}"
            )
        criticite = str(ligne["criticite"])
        if criticite not in CLASSES_CRITICITE:
            raise ValueError(
                f"Classe de criticité non reconnue à la ligne {index} : {criticite}"
            )
        resultats.append(
            {
                **ligne,
                "source": str(ligne["source"]),
                "texte_avant": str(ligne.get("texte_avant") or ""),
                "texte_apres": str(ligne.get("texte_apres") or ""),
                "criticite": criticite,
            }
        )
    return resultats


def _construire_pipeline(nom_modele: str, seed: int) -> Pipeline:
    """Construit une chaîne TF-IDF et classifieur déterministe."""
    if nom_modele == "tfidf_logreg":
        classifieur = LogisticRegression(
            class_weight="balanced",
            random_state=seed,
            max_iter=1000,
        )
    else:
        raise ValueError(f"Modèle non pris en charge : {nom_modele}")
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("classifieur", classifieur),
        ]
    )


def _charger_xgboost(seed: int, nombre_classes: int) -> Pipeline:
    """Construit la variante XGBoost ou laisse remonter ImportError."""
    from xgboost import XGBClassifier

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            (
                "classifieur",
                XGBClassifier(
                    random_state=seed,
                    eval_metric="mlogloss",
                    objective="multi:softprob",
                    num_class=nombre_classes,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _split_donnees(
    textes: Sequence[str],
    etiquettes: Sequence[str],
    seed: int,
) -> tuple[list[int], list[int], str]:
    """Stratifie si possible ; sinon utilise tout le petit corpus avec avertissement."""
    comptes = Counter(etiquettes)
    presentes = [classe for classe in CLASSES_CRITICITE if comptes[classe] > 0]
    if len(presentes) == len(CLASSES_CRITICITE) and min(
        comptes[classe] for classe in CLASSES_CRITICITE
    ) >= 2:
        taille_test = max(
            len(CLASSES_CRITICITE),
            math.ceil(len(etiquettes) * 0.2),
        )
        taille_test = min(taille_test, len(etiquettes) - len(CLASSES_CRITICITE))
        indices = list(range(len(etiquettes)))
        entrainement, test = train_test_split(
            indices,
            test_size=taille_test,
            random_state=seed,
            stratify=list(etiquettes),
        )
        return list(entrainement), list(test), "holdout_stratifie"

    message = (
        "Corpus trop petit ou déséquilibré pour un split stratifié ; évaluation "
        "sur les données d’entraînement uniquement. Les métriques de ce petit "
        "corpus fictif ne sont pas scientifiquement représentatives."
    )
    warnings.warn(message, RuntimeWarning, stacklevel=2)
    LOGGER.warning(message)
    indices = list(range(len(textes)))
    return indices, indices, "entrainement_sur_corpus_complet"


def _aligner_probabilites(
    matrice: Sequence[Sequence[float]],
    classes_source: Sequence[Any],
    classes_cibles: Sequence[str] = CLASSES_CRITICITE,
) -> list[list[float]]:
    """Réordonne les colonnes de probabilités selon les classes du contrat."""
    index_source = {str(classe): index for index, classe in enumerate(classes_source)}
    return [
        [
            float(ligne[index_source[classe]]) if classe in index_source else 0.0
            for classe in classes_cibles
        ]
        for ligne in matrice
    ]


def train_baselines(
    input_path: str | Path,
    output_dir: str | Path = "reports",
    model_dir: str | Path = "models",
    seed: int = 42,
) -> dict[str, Any]:
    """Entraîne, compare, évalue et sauvegarde le meilleur modèle disponible."""
    from src.ml.evaluate import compare_models, evaluate_classifier

    records = load_records(input_path)
    textes = [construire_feature(record) for record in records]
    etiquettes = [str(record["criticite"]) for record in records]
    indices_train, indices_test, mode_evaluation = _split_donnees(
        textes, etiquettes, seed
    )
    x_train = [textes[index] for index in indices_train]
    y_train = [etiquettes[index] for index in indices_train]
    x_test = [textes[index] for index in indices_test]
    y_test = [etiquettes[index] for index in indices_test]

    modeles: list[tuple[str, Pipeline, Any | None]] = [
        ("tfidf_logreg", _construire_pipeline("tfidf_logreg", seed), None)
    ]
    try:
        modeles.append(
            (
                "tfidf_xgboost",
                _charger_xgboost(seed, len(CLASSES_CRITICITE)),
                None,
            )
        )
    except ImportError:
        LOGGER.warning(
            "XGBoost indisponible ; le modèle tfidf_xgboost est ignoré."
        )

    repertoire_rapports = Path(output_dir)
    repertoire_modeles = Path(model_dir)
    repertoire_rapports.mkdir(parents=True, exist_ok=True)
    repertoire_modeles.mkdir(parents=True, exist_ok=True)
    rapports: dict[str, dict[str, Any]] = {}
    chemins_json: list[str] = []
    artefacts_modeles: dict[str, dict[str, Any]] = {}

    for nom, pipeline, _ in modeles:
        encodeur = None
        y_entree: Sequence[str] = y_train
        if nom == "tfidf_xgboost":
            from sklearn.preprocessing import LabelEncoder

            encodeur = LabelEncoder()
            y_entree = encodeur.fit_transform(y_train)
        pipeline.fit(x_train, y_entree)
        predit_brut = pipeline.predict(x_test)
        predictions = (
            encodeur.inverse_transform(predit_brut.astype(int)).tolist()
            if encodeur is not None
            else [str(valeur) for valeur in predit_brut]
        )
        probabilites = None
        if hasattr(pipeline, "predict_proba"):
            proba_brutes = pipeline.predict_proba(x_test)
            classes_brutes: Sequence[Any] = pipeline.classes_
            if encodeur is not None:
                classes_brutes = encodeur.inverse_transform(
                    [int(valeur) for valeur in pipeline.classes_]
                )
            probabilites = _aligner_probabilites(
                proba_brutes, classes_brutes
            )
        rapport = evaluate_classifier(
            y_test,
            predictions,
            list(CLASSES_CRITICITE),
            nom,
            repertoire_rapports,
            probabilites,
        )
        rapports[nom] = rapport
        chemins_json.append(
            str(repertoire_rapports / f"metrics_{nom}.json")
        )
        artefacts_modeles[nom] = {
            "pipeline": pipeline,
            "classes": list(CLASSES_CRITICITE),
            "nom_modele": nom,
            "encodeur": encodeur,
        }

    chemin_comparaison = repertoire_rapports / "comparison_baseline.md"
    compare_models(chemins_json, str(chemin_comparaison))
    meilleur_nom = max(
        rapports,
        key=lambda nom: float(rapports[nom]["metrics"]["f1_macro"]),
    )
    chemin_modele = repertoire_modeles / f"{meilleur_nom}.joblib"
    joblib.dump(artefacts_modeles[meilleur_nom], chemin_modele)
    return {
        "best_model": meilleur_nom,
        "model_path": str(chemin_modele),
        "metrics": rapports,
        "comparison_path": str(chemin_comparaison),
        "evaluation_mode": mode_evaluation,
    }


def predict_criticite(
    model_path: str | Path,
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prédit la classe, la confiance et les probabilités par classe."""
    artefact: Any = joblib.load(model_path)
    if isinstance(artefact, dict) and "pipeline" in artefact:
        pipeline = artefact["pipeline"]
        encodeur = artefact.get("encodeur")
        classes = list(artefact.get("classes", CLASSES_CRITICITE))
    else:
        pipeline = artefact
        encodeur = None
        classes = [str(classe) for classe in pipeline.classes_]
    features = [construire_feature(record) for record in records]
    probabilites_brutes = pipeline.predict_proba(features)
    classes_source: Sequence[Any] = pipeline.classes_
    if encodeur is not None:
        classes_source = encodeur.inverse_transform(
            [int(valeur) for valeur in pipeline.classes_]
        )
    probabilites = _aligner_probabilites(probabilites_brutes, classes_source, classes)
    resultats: list[dict[str, Any]] = []
    for ligne in probabilites:
        index_max = max(range(len(ligne)), key=ligne.__getitem__)
        resultats.append(
            {
                "criticite": classes[index_max],
                "score_confiance": float(ligne[index_max]),
                "probabilites_par_classe": {
                    classe: float(ligne[index_classe])
                    for index_classe, classe in enumerate(classes)
                },
            }
        )
    return resultats


def main() -> None:
    """Expose l’entraînement baseline en ligne de commande."""
    parseur = argparse.ArgumentParser(
        description="Entraîne une baseline TF-IDF de criticité."
    )
    parseur.add_argument("--input", required=True, help="CSV annoté ou JSON fictif.")
    parseur.add_argument("--output-dir", default="reports")
    parseur.add_argument("--model-dir", default="models")
    parseur.add_argument("--seed", type=int, default=42)
    arguments = parseur.parse_args()
    resultat = train_baselines(
        arguments.input,
        arguments.output_dir,
        arguments.model_dir,
        arguments.seed,
    )
    print(
        f"Meilleur modèle : {resultat['best_model']} "
        f"({resultat['model_path']})."
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
