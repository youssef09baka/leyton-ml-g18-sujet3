"""Tests extractifs des entités réglementaires fictives."""

from __future__ import annotations

from src.ml.entities import extract_entities, extract_entities_change


def test_extraction_retrouve_taux_montant_date_article_et_boi() -> None:
    """Toutes les entités retournées proviennent directement du texte."""
    texte = (
        "Exemple fictif : l’article 244 quater B du CGI indique 14 % "
        "et 35 000 euros à compter du 01/02/2026 (BOI-FICTIF-TEST)."
    )

    resultat = extract_entities(texte)

    assert [item["valeur"] for item in resultat["taux"]] == ["14 %"]
    assert [item["valeur"] for item in resultat["montants_plafonds"]] == [
        "35 000 euros"
    ]
    assert [item["valeur"] for item in resultat["dates"]] == ["01/02/2026"]
    assert [item["valeur"] for item in resultat["articles_cgi"]] == [
        "article 244 quater B"
    ]
    assert [item["valeur"] for item in resultat["references_cgi"]] == ["CGI"]
    assert [item["valeur"] for item in resultat["references_boi"]] == [
        "BOI-FICTIF-TEST"
    ]
    for categorie in resultat.values():
        for entite in categorie:
            extrait = texte[entite["debut"]:entite["fin"]]
            assert extrait == entite["valeur"]


def test_comparaison_avant_apres_ne_fabrique_aucune_interpretation() -> None:
    """Une valeur absente avant est identifiée comme nouvelle sans portée juridique."""
    avant = "Exemple fictif : taux illustratif de 12 %."
    apres = "Exemple fictif : taux illustratif de 14 %, plafond 35 000 euros."

    resultat = extract_entities_change(avant, apres)

    assert [item["valeur"] for item in resultat["nouveaux"]["taux"]] == ["14 %"]
    assert [
        item["valeur"] for item in resultat["nouveaux"]["montants_plafonds"]
    ] == ["35 000 euros"]
    assert resultat["texte_avant"] == avant
    assert resultat["texte_apres"] == apres
