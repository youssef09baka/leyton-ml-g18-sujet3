"""Tests unitaires de la persistance SQLite de l'ingestion."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src.ingestion.db import (
    get_connection,
    init_db,
    seed_consultants,
    seed_sample_corpus,
)

RACINE = Path(__file__).resolve().parents[1]
CHEMIN_CONSULTANTS = RACINE / "data" / "consultants.json"
CHEMIN_CORPUS = RACINE / "data" / "raw" / "sample_corpus_fictif.json"
TABLES_ATTENDUES = {
    "documents",
    "document_versions",
    "changements",
    "consultants",
    "alertes",
    "feedbacks",
    "syntheses",
}


def test_init_db_cree_les_sept_tables(tmp_path: Path) -> None:
    """Vérifie la création des sept tables contractuelles."""
    chemin_db = tmp_path / "test.db"
    init_db(chemin_db)

    with closing(get_connection(chemin_db)) as connexion:
        tables = {
            ligne[0]
            for ligne in connexion.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

    assert TABLES_ATTENDUES.issubset(tables)


def test_cles_etrangeres_activees_et_respectees(tmp_path: Path) -> None:
    """Vérifie l'activation des clés étrangères et le rejet d'une référence orpheline."""
    chemin_db = tmp_path / "test.db"
    init_db(chemin_db)

    with closing(get_connection(chemin_db)) as connexion:
        assert connexion.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            connexion.execute(
                """
                INSERT INTO document_versions (
                    document_id, numero_version, date_collecte,
                    empreinte_contenu
                ) VALUES (999, 1, '2025-01-01T00:00:00+00:00', 'empreinte')
                """
            )


def test_seed_consultants_est_idempotent(tmp_path: Path) -> None:
    """Vérifie que les quatre profils sont chargés sans doublons."""
    chemin_db = tmp_path / "test.db"
    init_db(chemin_db)

    assert seed_consultants(CHEMIN_CONSULTANTS, chemin_db) == 4
    assert seed_consultants(CHEMIN_CONSULTANTS, chemin_db) == 4

    with closing(get_connection(chemin_db)) as connexion:
        lignes = connexion.execute(
            "SELECT code_profil FROM consultants ORDER BY code_profil"
        ).fetchall()
    assert [ligne[0] for ligne in lignes] == [
        "CII_PME",
        "CIR_BIOTECH_SANTE",
        "CIR_IT_IA",
        "CONTROLE_FISCAL",
    ]


def test_seed_corpus_charge_tous_les_exemples_sans_ecraser(tmp_path: Path) -> None:
    """Vérifie le chargement du corpus fictif et sa répétition sans doublons."""
    chemin_db = tmp_path / "test.db"
    init_db(chemin_db)
    donnees = json.loads(CHEMIN_CORPUS.read_text(encoding="utf-8"))
    nombre_exemples = len(donnees["exemples"])
    assert nombre_exemples == 12
    assert {
        classe: sum(exemple["criticite"] == classe for exemple in donnees["exemples"])
        for classe in ("Critique", "Important", "Bruit")
    } == {"Critique": 4, "Important": 4, "Bruit": 4}

    assert seed_sample_corpus(CHEMIN_CORPUS, chemin_db) == nombre_exemples
    assert seed_sample_corpus(CHEMIN_CORPUS, chemin_db) == 0

    with closing(get_connection(chemin_db)) as connexion:
        nombre_documents = connexion.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        nombre_versions = connexion.execute("SELECT COUNT(*) FROM document_versions").fetchone()[0]
        changements = connexion.execute(
            "SELECT COUNT(*), COUNT(DISTINCT type_changement) FROM changements"
        ).fetchone()
        textes = connexion.execute(
            "SELECT COUNT(*) FROM changements WHERE texte_avant IS NOT NULL AND texte_apres IS NOT NULL"
        ).fetchone()[0]
    assert nombre_documents == nombre_exemples
    assert nombre_versions == nombre_exemples * 2
    assert changements[0] == nombre_exemples
    assert textes == nombre_exemples
