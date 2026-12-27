"""Tests hors ligne d’explicabilité et d’Active Learning."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import pytest

from src.ingestion.db import init_db, seed_consultants, seed_sample_corpus
from src.ml.active_learning import (
    export_reannotation_batch,
    get_feedback_statistics,
    record_human_feedback,
    select_uncertain_samples,
)
from src.ml.baseline_criticite import (
    CLASSES_CRITICITE,
    _construire_pipeline,
    construire_feature,
)
from src.ml.explain import explain_tfidf_prediction


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    """Initialise une base fictive dans le répertoire temporaire du test."""
    database = tmp_path / "veille.db"
    racine = Path(__file__).resolve().parents[1]
    init_db(database)
    seed_consultants(racine / "data" / "consultants.json", database)
    seed_sample_corpus(racine / "data" / "raw" / "sample_corpus_fictif.json", database)
    return database


def _modele_logreg(chemin: Path) -> tuple[Path, dict[str, Any]]:
    """Entraîne un petit modèle linéaire fictif et l’enregistre dans tmp_path."""
    textes = {
        "Critique": [
            "critique obligation éligibilité",
            "critique critère déterminant",
            "critique échéance obligation",
        ],
        "Important": [
            "notice justificatif formulaire",
            "important pièce dossier",
            "formulaire justificatif procédure",
        ],
        "Bruit": [
            "coquille typographie mise en page",
            "bruit correction éditoriale",
            "mise en page coquille",
        ],
    }
    enregistrements: list[dict[str, str]] = []
    for classe, phrases in textes.items():
        for index, phrase in enumerate(phrases):
            enregistrements.append(
                {
                    "source": "BOFIP",
                    "texte_avant": f"Exemple fictif avant {index}.",
                    "texte_apres": f"Exemple fictif {phrase}.",
                    "criticite": classe,
                }
            )
    pipeline = _construire_pipeline("tfidf_logreg", 42)
    pipeline.fit(
        [construire_feature(record) for record in enregistrements],
        [record["criticite"] for record in enregistrements],
    )
    model_path = chemin / "tfidf_logreg.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "classes": list(CLASSES_CRITICITE),
            "nom_modele": "tfidf_logreg",
            "encodeur": None,
        },
        model_path,
    )
    record = {
        "source": "BOFIP",
        "texte_avant": "coquille typographie notice justificatif",
        "texte_apres": "critique obligation éligibilité",
    }
    return model_path, record


def test_explicabilite_logreg_retourne_termes_pour_et_contre(
    tmp_path: Path,
) -> None:
    """Les contributions sont calculées à partir des poids et valeurs TF-IDF."""
    model_path, record = _modele_logreg(tmp_path)

    explication = explain_tfidf_prediction(model_path, record, top_k=5)

    assert explication["classe_predite"] == "Critique"
    assert explication["methode"] == "tfidf_coef_x_tfidf"
    assert explication["mots_pour"]
    assert explication["mots_contre"]
    assert all(
        isinstance(mot["contribution"], float)
        for mot in explication["mots_pour"] + explication["mots_contre"]
    )
    json.dumps(explication, ensure_ascii=False)


def test_selection_incertaine_margin_et_entropy() -> None:
    """La marge choisit les cas serrés et l’entropie les distributions diffuses."""
    predictions = [
        {
            "alerte_id": 1,
            "probabilites_par_classe": {
                "Critique": 0.51,
                "Important": 0.49,
                "Bruit": 0.0,
            },
        },
        {
            "alerte_id": 2,
            "probabilites_par_classe": {
                "Critique": 0.90,
                "Important": 0.05,
                "Bruit": 0.05,
            },
        },
    ]

    marge = select_uncertain_samples(predictions, top_k=1, strategy="margin")
    entropie = select_uncertain_samples(predictions, top_k=1, strategy="entropy")

    assert marge[0]["alerte_id"] == 1
    assert entropie[0]["alerte_id"] == 1
    assert marge[0]["strategie_incertitude"] == "margin"
    assert entropie[0]["score_incertitude"] > 0


def test_feedback_sqlite_append_only_et_export_csv(
    seeded_db: Path,
    tmp_path: Path,
) -> None:
    """Les feedbacks sont historisés et le lot respecte l’en-tête du guide."""
    connexion = sqlite3.connect(seeded_db)
    try:
        paire = connexion.execute(
            """
            SELECT a.id, a.consultant_id, a.changement_id
            FROM alertes a
            WHERE a.changement_id = (
                SELECT changement_id FROM alertes
                GROUP BY changement_id HAVING COUNT(*) > 1 LIMIT 1
            )
            ORDER BY a.id LIMIT 2
            """
        ).fetchall()
    finally:
        connexion.close()
    assert len(paire) == 2
    premiere, seconde = paire

    record_human_feedback(
        seeded_db,
        int(premiere[0]),
        int(premiere[1]),
        "Faux positif",
        "Commentaire fictif anonymisé.",
    )
    record_human_feedback(
        seeded_db,
        int(seconde[0]),
        int(seconde[1]),
        "Pertinent",
    )
    with pytest.raises(ValueError):
        record_human_feedback(seeded_db, int(premiere[0]), int(premiere[1]), "À revoir")

    statistiques = get_feedback_statistics(seeded_db)
    assert statistiques == {"Faux positif": 1, "Pertinent": 1}

    chemin_csv = tmp_path / "lot.csv"
    resultat = export_reannotation_batch(seeded_db, chemin_csv, top_k=20)
    with chemin_csv.open("r", encoding="utf-8", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        lignes = list(lecteur)
        assert lecteur.fieldnames == [
            "diff_id",
            "source",
            "date_publication",
            "texte_avant",
            "texte_apres",
            "criticite",
            "consultants_cibles",
            "commentaire",
            "annotateur",
        ]
    assert resultat["nombre_lignes"] >= 1
    assert resultat["desaccords"] >= 1
    assert any("désaccord humain" in ligne["commentaire"] for ligne in lignes)
    assert all(ligne["annotateur"] == "" for ligne in lignes)

    chemin_csv_attribue = tmp_path / "lot-attribue.csv"
    export_reannotation_batch(
        seeded_db,
        chemin_csv_attribue,
        top_k=20,
        annotateur="annotateur_fictif",
    )
    with chemin_csv_attribue.open("r", encoding="utf-8", newline="") as fichier:
        lignes_attribuees = list(csv.DictReader(fichier))
    assert lignes_attribuees
    assert all(
        ligne["annotateur"] == "annotateur_fictif"
        for ligne in lignes_attribuees
    )
