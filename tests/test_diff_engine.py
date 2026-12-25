"""Tests hors ligne de normalisation, diff et persistance idempotente."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.diff.diff_engine import (
    compute_diff,
    detect_and_store_diffs,
    is_cosmetic_change,
    normalize_text,
)
from src.ingestion.collector import ingest_document


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Crée les trois tables nécessaires selon le contrat SQLite partagé."""
    chemin = tmp_path / "veille.db"
    connexion = sqlite3.connect(chemin)
    connexion.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            url TEXT NOT NULL UNIQUE,
            titre TEXT,
            date_publication TEXT,
            date_premiere_collecte TEXT,
            date_derniere_collecte TEXT,
            actif INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE document_versions (
            id INTEGER PRIMARY KEY,
            document_id INTEGER NOT NULL REFERENCES documents(id),
            numero_version INTEGER NOT NULL,
            date_collecte TEXT NOT NULL,
            contenu_brut TEXT,
            contenu_normalise TEXT,
            empreinte_contenu TEXT NOT NULL,
            format_source TEXT,
            UNIQUE(document_id, numero_version),
            UNIQUE(document_id, empreinte_contenu)
        );
        CREATE TABLE changements (
            id INTEGER PRIMARY KEY,
            document_id INTEGER NOT NULL REFERENCES documents(id),
            version_avant_id INTEGER REFERENCES document_versions(id),
            version_apres_id INTEGER NOT NULL REFERENCES document_versions(id),
            texte_avant TEXT,
            texte_apres TEXT,
            type_changement TEXT NOT NULL
                CHECK (type_changement IN ('ajout', 'modification', 'suppression')),
            date_detection TEXT NOT NULL,
            empreinte_diff TEXT NOT NULL,
            UNIQUE(document_id, empreinte_diff)
        );
        """
    )
    connexion.close()
    return chemin


def test_normalisation_et_changement_cosmetique() -> None:
    """Les espaces, balises et variantes typographiques ne créent pas de diff."""
    assert normalize_text("<p>Une&nbsp;phrase</p>") == "Une phrase"
    assert is_cosmetic_change(
        "L’entreprise — fictive.",
        "L’entreprise - fictive.",
    )
    assert not is_cosmetic_change("12 %", "14 %")


def test_diff_cite_exactement_le_texte_apres_et_extrait_les_signaux() -> None:
    """La citation est extractive et les valeurs restent dans le diff."""
    apres = (
        "Exemple fictif : l’article 244 quater B du CGI indique 14 % "
        "et 35 000 euros à compter du 01/02/2026 (BOI-FICTIF-TEST)."
    )
    resultat = compute_diff("Exemple fictif : aucun seuil indiqué.", apres)

    assert resultat["texte_cite"] in apres
    assert "14 %" in resultat["signaux_reglementaires"]["pourcentages"]
    assert any("35 000 euros" in montant for montant in resultat["signaux_reglementaires"]["montants"])
    assert "01/02/2026" in resultat["signaux_reglementaires"]["dates_annees"]
    references = resultat["signaux_reglementaires"]["references"]
    assert any("244 quater B" in reference for reference in references)
    assert "CGI" in references
    assert "BOI-FICTIF-TEST" in references


def test_detection_persiste_une_fois_chaque_paire(db_path: Path) -> None:
    """Le pipeline ingestion → diff insère le changement une seule fois."""
    precedent = ingest_document(
        {
            "source": "AGENCE",
            "url": "https://example.invalid/diff/1",
            "date_publication": "2026-01-01",
            "contenu": "Exemple fictif : la notice est disponible.",
        },
        db_path,
    )
    courant = ingest_document(
        {
            "source": "AGENCE",
            "url": "https://example.invalid/diff/1",
            "date_publication": "2026-01-01",
            "contenu": "Exemple fictif : la notice ajoute un justificatif.",
        },
        db_path,
    )

    premiere_detection = detect_and_store_diffs(db_path)
    seconde_detection = detect_and_store_diffs(db_path)
    connexion = sqlite3.connect(db_path)
    try:
        lignes = connexion.execute(
            """
            SELECT version_avant_id, version_apres_id, texte_avant, texte_apres
            FROM changements
            """
        ).fetchall()
    finally:
        connexion.close()

    assert len(premiere_detection) == 1
    assert seconde_detection == []
    assert lignes == [
        (
            precedent.version_id,
            courant.version_id,
            "Exemple fictif : la notice est disponible.",
            "Exemple fictif : la notice ajoute un justificatif.",
        )
    ]
