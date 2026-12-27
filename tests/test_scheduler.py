"""Tests hors ligne du planificateur de synchronisation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.ingestion.db import get_connection, init_db
from src.ingestion.scheduler import (
    INTERVALLES_FREQUENCE,
    compute_next_check_at,
    get_source_sync_state,
    is_source_due,
    record_sync_result,
)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Initialise le schéma complet dans une base temporaire."""
    chemin = tmp_path / "sync.db"
    init_db(chemin)
    return chemin


def test_frequences_correspondent_aux_intervalles_attendus() -> None:
    """Chaque fréquence conserve son intervalle calendaire documenté."""
    assert {
        frequence: intervalle.days
        for frequence, intervalle in INTERVALLES_FREQUENCE.items()
    } == {
        "quotidien": 1,
        "hebdomadaire": 7,
        "mensuel": 30,
        "trimestriel": 90,
        "annuel": 365,
    }


def test_echeance_est_due_a_la_borne_et_forcee_si_demande() -> None:
    """La source est due à l’instant exact prévu et force ignore l’échéance."""
    maintenant = datetime(2026, 12, 27, tzinfo=timezone.utc)
    etat = {
        "last_checked_at": (maintenant - timedelta(days=7)).isoformat(),
    }
    pas_encore_due = {
        "last_checked_at": (maintenant - timedelta(days=6)).isoformat(),
    }

    assert is_source_due(etat, "hebdomadaire", maintenant) is True
    assert is_source_due(pas_encore_due, "hebdomadaire", maintenant) is False
    assert is_source_due(pas_encore_due, "hebdomadaire", maintenant, force=True)
    assert compute_next_check_at(
        etat,
        "hebdomadaire",
        maintenant,
    ) == maintenant


def test_source_sans_etat_est_immediatement_due() -> None:
    """Une source jamais vérifiée est planifiée immédiatement."""
    maintenant = datetime(2026, 12, 27, tzinfo=timezone.utc)

    assert is_source_due(None, "mensuel", maintenant)
    assert compute_next_check_at(None, "mensuel", maintenant) == maintenant
    with pytest.raises(ValueError, match="Fréquence inconnue"):
        compute_next_check_at(None, "instantane", maintenant)


def test_etat_technique_conserve_succes_et_compte_les_erreurs(
    db_path: Path,
) -> None:
    """Les statuts d’échec s’accumulent puis le succès remet le compteur à zéro."""
    debut = datetime(2026, 12, 27, tzinfo=timezone.utc)
    erreur = record_sync_result(
        db_path,
        "source-test",
        "web",
        "quotidien",
        "ERROR",
        now=debut,
        error="Erreur fictive.",
    )
    ignoree = record_sync_result(
        db_path,
        "source-test",
        "web",
        "quotidien",
        "SKIPPED",
        now=debut + timedelta(minutes=1),
    )
    succes = record_sync_result(
        db_path,
        "source-test",
        "web",
        "quotidien",
        "NOT_MODIFIED",
        now=debut + timedelta(minutes=2),
        etag='"v1"',
        last_modified="Sat, 26 Dec 2026 00:00:00 GMT",
        last_content_hash="a" * 64,
    )

    assert erreur["consecutive_failures"] == 1
    assert ignoree["consecutive_failures"] == 1
    assert ignoree["last_error"] == "Erreur fictive."
    assert succes["last_status"] == "NOT_MODIFIED"
    assert succes["consecutive_failures"] == 0
    assert succes["last_error"] is None
    assert succes["last_success_at"] == (debut + timedelta(minutes=2)).isoformat()
    assert succes["etag"] == '"v1"'
    assert get_source_sync_state(db_path, "source-test") == succes

    connexion = get_connection(db_path)
    try:
        nombre_tables_metier = connexion.execute(
            """
            SELECT COUNT(*) FROM sqlite_master
            WHERE type = 'table' AND name IN (
                'documents', 'document_versions', 'changements', 'consultants',
                'alertes', 'feedbacks', 'syntheses'
            )
            """
        ).fetchone()[0]
        assert nombre_tables_metier == 7
    finally:
        connexion.close()


def test_etat_source_refuse_un_statut_invalide(db_path: Path) -> None:
    """Le CHECK applicatif empêche de persister un statut hors contrat."""
    with pytest.raises(ValueError, match="Statut de synchronisation inconnu"):
        record_sync_result(
            db_path,
            "source-test",
            "rss",
            "quotidien",
            "FAILED",
        )
