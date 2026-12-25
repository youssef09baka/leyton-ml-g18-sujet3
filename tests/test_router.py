"""Tests hors ligne du routage explicable et anti-bruit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pytest

from src.ml.baseline_criticite import (
    CLASSES_CRITICITE,
    _construire_pipeline,
    construire_feature,
    predict_criticite,
)
from src.ml.router import evaluate_routing, route_alert

_PROFILS = [
    {
        "consultant_id": "CIR_IT_IA",
        "description_metier": "Recherche fictive en informatique, logiciel et intelligence artificielle.",
        "mots_cles_prioritaires": ["logiciel", "intelligence artificielle", "algorithme"],
        "sources_preferees": ["BOFIP", "LEGIFRANCE", "AGENCE"],
        "seuil_criticite_min": "Important",
    },
    {
        "consultant_id": "CIR_BIOTECH_SANTE",
        "description_metier": "Recherche fictive en biotechnologies, santé et biologie.",
        "mots_cles_prioritaires": ["biotechnologie", "santé", "biologie"],
        "sources_preferees": ["BOFIP", "LEGIFRANCE", "AGENCE"],
        "seuil_criticite_min": "Important",
    },
    {
        "consultant_id": "CII_PME",
        "description_metier": "Innovation fictive des PME et conception de prototypes.",
        "mots_cles_prioritaires": ["CII", "PME", "innovation", "prototype"],
        "sources_preferees": ["BOFIP", "LEGIFRANCE", "AGENCE"],
        "seuil_criticite_min": "Important",
    },
    {
        "consultant_id": "CONTROLE_FISCAL",
        "description_metier": "Contrôle fiscal fictif et justificatifs.",
        "mots_cles_prioritaires": ["contrôle fiscal", "justificatif", "rescrit"],
        "sources_preferees": ["BOFIP", "LEGIFRANCE"],
        "seuil_criticite_min": "Critique",
    },
]


@pytest.fixture
def consultants_path(tmp_path: Path) -> Path:
    """Crée des profils explicitement fictifs dans un fichier temporaire."""
    chemin = tmp_path / "consultants.json"
    chemin.write_text(
        json.dumps(_PROFILS, ensure_ascii=False),
        encoding="utf-8",
    )
    return chemin


def test_bruit_ne_declenche_jamais_de_routage(consultants_path: Path) -> None:
    """Une criticité Bruit retourne une liste de cibles obligatoirement vide."""
    resultat = route_alert(
        {
            "source": "BOFIP",
            "texte_apres": "Exemple fictif : prototype et contrôle fiscal.",
            "criticite": "Bruit",
        },
        consultants_path,
    )

    assert resultat["consultants_cibles"] == []
    assert "Bruit" in resultat["motif"]
    assert resultat["methode_routage"] == "tfidf"


@pytest.mark.parametrize(
    ("texte", "profil"),
    [
        ("Logiciel d’intelligence artificielle et algorithme fictif.", "CIR_IT_IA"),
        ("Biotechnologie, santé et biologie fictives.", "CIR_BIOTECH_SANTE"),
        ("Prototype d’innovation destiné à une PME fictive.", "CII_PME"),
        ("Contrôle fiscal et justificatif fictif.", "CONTROLE_FISCAL"),
    ],
)
def test_routage_metier_et_termes_declencheurs(
    consultants_path: Path,
    texte: str,
    profil: str,
) -> None:
    """Les mots-clés métier expliquent le profil sélectionné."""
    resultat = route_alert(
        {"source": "BOFIP", "texte_apres": texte, "criticite": "Critique"},
        consultants_path,
        threshold=0.1,
    )

    assert profil in resultat["consultants_cibles"]
    assert resultat["termes_declencheurs"][profil]


def test_routage_multilabel_et_filtrage_du_seuil(consultants_path: Path) -> None:
    """Plusieurs profils peuvent être retenus, mais un seuil critique est strict."""
    alerte = {
        "source": "AGENCE",
        "texte_apres": "Un prototype logiciel fictif pour une PME.",
        "criticite": "Important",
    }
    resultat = route_alert(alerte, consultants_path, threshold=0.1)
    assert "CII_PME" in resultat["consultants_cibles"]
    assert "CIR_IT_IA" in resultat["consultants_cibles"]
    assert resultat["scores_par_profil"]["CONTROLE_FISCAL"] == 0.0

    alerte_critique = {
        **alerte,
        "texte_apres": "Un contrôle fiscal demande un justificatif fictif.",
        "criticite": "Important",
    }
    resultat_filtre = route_alert(
        alerte_critique, consultants_path, threshold=0.0
    )
    assert "CONTROLE_FISCAL" not in resultat_filtre["consultants_cibles"]


def test_evaluation_multilabel_ecrit_les_metriques(
    consultants_path: Path,
    tmp_path: Path,
) -> None:
    """L’évaluation commune produit le JSON multi-label dans tmp_path."""
    samples = [
        {
            "source": "AGENCE",
            "texte_apres": "Prototype et innovation pour une PME fictive.",
            "criticite": "Important",
            "consultants_cibles": ["CII_PME"],
        },
        {
            "source": "BOFIP",
            "texte_apres": "Correction typographique fictive.",
            "criticite": "Bruit",
            "consultants_cibles": [],
        },
    ]
    resultat = evaluate_routing(
        samples,
        consultants_path,
        output_dir=tmp_path,
    )

    assert resultat["type_tache"] == "multi-label"
    assert (tmp_path / "metrics_routing_tfidf.json").is_file()


def test_chaine_prediction_criticite_vers_routeur(
    consultants_path: Path,
    tmp_path: Path,
) -> None:
    """Le dictionnaire produit par predict_criticite est routable directement."""
    records: list[dict[str, Any]] = [
        {
            "source": "AGENCE",
            "texte_avant": f"Exemple fictif avant {index}.",
            "texte_apres": "Prototype logiciel fictif et innovation de PME.",
            "criticite": "Important",
        }
        for index in range(3)
    ] + [
        {
            "source": "BOFIP",
            "texte_avant": f"Exemple fictif avant {index}.",
            "texte_apres": "Changement critique fictif d’une condition d’éligibilité.",
            "criticite": "Critique",
        }
        for index in range(3)
    ] + [
        {
            "source": "LEGIFRANCE",
            "texte_avant": f"Exemple fictif avant {index}.",
            "texte_apres": "Coquille typographique fictive sans effet.",
            "criticite": "Bruit",
        }
        for index in range(3)
    ]
    pipeline = _construire_pipeline("tfidf_logreg", 42)
    pipeline.fit(
        [construire_feature(record) for record in records],
        [record["criticite"] for record in records],
    )
    model_path = tmp_path / "modele.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "classes": list(CLASSES_CRITICITE),
            "nom_modele": "tfidf_logreg",
            "encodeur": None,
        },
        model_path,
    )
    nouveaux = [
        {
            "source": "AGENCE",
            "texte_avant": "Notice fictive avant.",
            "texte_apres": "Prototype logiciel fictif et innovation de PME.",
        }
    ]

    prediction = predict_criticite(model_path, nouveaux)[0]
    alerte = {**nouveaux[0], **prediction}
    resultat = route_alert(alerte, consultants_path, threshold=0.0)

    assert alerte["criticite"] in CLASSES_CRITICITE
    assert set(alerte["probabilites_par_classe"]) == set(CLASSES_CRITICITE)
    assert isinstance(resultat["consultants_cibles"], list)
