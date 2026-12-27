"""Tests de synthèse extractive et de contrôle de provenance."""

from __future__ import annotations

import sqlite3
import json
from pathlib import Path

import pytest

from src.ingestion.db import init_db, seed_consultants, seed_sample_corpus
from src.ml.active_learning import record_human_feedback
from src.synthesis.generator import _rendre_html, generate_synthesis


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    """Prépare uniquement des exemples fictifs dans une base temporaire."""
    database = tmp_path / "veille.db"
    racine = Path(__file__).resolve().parents[1]
    init_db(database)
    seed_consultants(racine / "data" / "consultants.json", database)
    seed_sample_corpus(racine / "data" / "raw" / "sample_corpus_fictif.json", database)
    return database


def test_synthese_extractives_cite_la_version_et_est_idempotente(
    seeded_db: Path,
    tmp_path: Path,
) -> None:
    """Le rendu conserve la citation exacte et une seconde exécution ne duplique pas."""
    connexion = sqlite3.connect(seeded_db)
    try:
        alerte_id, consultant_id, date_publication = connexion.execute(
            """
            SELECT a.id, a.consultant_id, d.date_publication
            FROM alertes a
            JOIN changements ch ON ch.id = a.changement_id
            JOIN documents d ON d.id = ch.document_id
            WHERE a.classe_criticite = 'Critique'
            LIMIT 1
            """
        ).fetchone()
    finally:
        connexion.close()
    record_human_feedback(
        seeded_db,
        int(alerte_id),
        int(consultant_id),
        "Pertinent",
    )
    date_debut = str(date_publication)[:10]
    sortie = tmp_path / "syntheses"

    premiere = generate_synthesis(
        date_debut,
        date_debut,
        seeded_db,
        sortie,
    )
    seconde = generate_synthesis(
        date_debut,
        date_debut,
        seeded_db,
        sortie,
    )
    contenu_source = premiere["citations"][0]["texte_cite"]

    assert premiere["id"] == seconde["id"]
    assert premiere["statut_validation"] == "BROUILLON"
    assert premiere["citations"][0]["url"].startswith("https://example.invalid/")
    assert contenu_source in premiere["contenu"]
    assert Path(premiere["fichiers"]["markdown"]).is_file()
    html_document = Path(premiere["fichiers"]["html"]).read_text(encoding="utf-8")
    assert contenu_source in html_document
    connexion = sqlite3.connect(seeded_db)
    try:
        assert connexion.execute("SELECT COUNT(*) FROM syntheses").fetchone()[0] == 1
    finally:
        connexion.close()


def test_synthese_vide_ne_fabrique_pas_de_citation(
    seeded_db: Path,
    tmp_path: Path,
) -> None:
    """Une période sans feedback pertinent produit un brouillon explicitement vide."""
    synthese = generate_synthesis(
        "2099-01-01",
        "2099-01-31",
        seeded_db,
        tmp_path,
    )

    assert synthese["citations"] == []
    assert "Aucune alerte marquée" in synthese["contenu"]


def test_borne_fin_inclut_les_publications_avec_horodatage(
    seeded_db: Path,
    tmp_path: Path,
) -> None:
    """La date de fin inclut les timestamps jusqu’à la fin de la journée."""
    connexion = sqlite3.connect(seeded_db)
    try:
        alerte_id, consultant_id, document_id, date_publication = connexion.execute(
            """
            SELECT a.id, a.consultant_id, d.id, d.date_publication
            FROM alertes a
            JOIN changements ch ON ch.id = a.changement_id
            JOIN documents d ON d.id = ch.document_id
            WHERE a.classe_criticite = 'Critique'
            LIMIT 1
            """
        ).fetchone()
        connexion.execute(
            "UPDATE documents SET date_publication = ? WHERE id = ?",
            (f"{str(date_publication)[:10]}T23:59:59Z", document_id),
        )
        connexion.commit()
    finally:
        connexion.close()
    record_human_feedback(
        seeded_db,
        int(alerte_id),
        int(consultant_id),
        "Pertinent",
    )

    date_cible = str(date_publication)[:10]
    synthese = generate_synthesis(
        date_cible,
        date_cible,
        seeded_db,
        tmp_path,
    )

    assert synthese["citations"]
    assert all(
        citation["date_publication"].startswith(date_cible)
        for citation in synthese["citations"]
    )


def test_citation_manquante_bloque_la_generation(
    seeded_db: Path,
) -> None:
    """Une citation non vérifiable sur la version empêche l’écriture du brouillon."""
    connexion = sqlite3.connect(seeded_db)
    try:
        alerte_id, consultant_id, date_publication = connexion.execute(
            """
            SELECT a.id, a.consultant_id, d.date_publication
            FROM alertes a
            JOIN changements ch ON ch.id = a.changement_id
            JOIN documents d ON d.id = ch.document_id
            LIMIT 1
            """
        ).fetchone()
        connexion.execute(
            "UPDATE alertes SET texte_cite = 'citation fabriquée' WHERE id = ?",
            (alerte_id,),
        )
        connexion.commit()
    finally:
        connexion.close()
    record_human_feedback(
        seeded_db,
        int(alerte_id),
        int(consultant_id),
        "Pertinent",
    )

    with pytest.raises(ValueError, match="Provenance ou citation invalide"):
        generate_synthesis(str(date_publication)[:10], str(date_publication)[:10], seeded_db)


def test_url_javascript_est_affichee_sans_lien_cliquable() -> None:
    """Une URL au schéma non sûr apparaît en texte, jamais dans un href."""
    html_document = _rendre_html(
        "2026-01-01",
        "2026-01-31",
        [
            {
                "titre": "Document fictif",
                "document_id": 1,
                "url": "javascript:alert(1)",
                "criticite": "Important",
                "texte_cite": "Extrait fictif.",
                "source": "SOURCE_FICTIVE",
                "date_publication": "2026-01-10",
                "consultants_cibles": ["CIR_IT_IA"],
            }
        ],
    )

    assert 'href="javascript:' not in html_document
    assert "javascript:alert(1)" in html_document


def test_alerte_bruit_pertinente_est_exclue_de_la_synthese(
    seeded_db: Path,
    tmp_path: Path,
) -> None:
    """Un bruit même marqué pertinent n'entre ni dans le texte ni les citations."""
    connexion = sqlite3.connect(seeded_db)
    try:
        alerte_id, date_publication = connexion.execute(
            """
            SELECT a.id, d.date_publication
            FROM alertes a
            JOIN changements ch ON ch.id = a.changement_id
            JOIN documents d ON d.id = ch.document_id
            LIMIT 1
            """
        ).fetchone()
        connexion.execute(
            """
            UPDATE alertes
            SET classe_criticite = 'Bruit', statut = 'PERTINENT'
            WHERE id = ?
            """,
            (alerte_id,),
        )
        connexion.commit()
    finally:
        connexion.close()

    date_cible = str(date_publication)[:10]
    synthese = generate_synthesis(
        date_cible,
        date_cible,
        seeded_db,
        tmp_path,
    )

    assert synthese["citations"] == []
    connexion = sqlite3.connect(seeded_db)
    try:
        citations_json = connexion.execute(
            "SELECT citations_json FROM syntheses WHERE id = ?",
            (synthese["id"],),
        ).fetchone()[0]
    finally:
        connexion.close()
    assert json.loads(citations_json) == []
    assert "Bruit" not in synthese["contenu"]
