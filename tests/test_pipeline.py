"""Tests d’intégration hors ligne du pipeline complet."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src import pipeline
from src.app.data_loader import load_alerts
from src.ingestion.db import init_db
from src.pipeline import run_pipeline


def test_pipeline_est_lisible_et_idempotent(tmp_path: Path) -> None:
    """Le rejeu, le diff, les alertes et leur relecture sont idempotents."""
    racine = Path(__file__).resolve().parents[1]
    base = tmp_path / "pipeline.db"
    corpus = racine / "data" / "raw" / "sample_corpus_fictif.json"
    init_db(base)

    premier = run_pipeline(corpus, base)
    alertes, source_sqlite = load_alerts(base)
    second = run_pipeline(corpus, base)

    assert premier["changements_detectes"] == 11
    assert premier["alertes_inserees"] > 0
    assert premier["alertes_traitees"] == 11
    assert source_sqlite is True
    assert not alertes.empty
    assert not alertes["donnees_demo"].any()
    assert alertes["texte_cite"].str.strip().ne("").all()
    assert not (
        alertes.loc[alertes["criticite"] == "Bruit", "consultants_cibles"]
        .map(bool)
        .any()
    )
    assert second["changements_detectes"] == 0
    assert second["alertes_inserees"] == 0
    assert second["alertes_traitees"] == 11

    connexion = sqlite3.connect(base)
    try:
        assert connexion.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 12
        assert connexion.execute("SELECT COUNT(*) FROM changements").fetchone()[0] == 11
        nombre_alertes = connexion.execute("SELECT COUNT(*) FROM alertes").fetchone()[0]
        assert nombre_alertes == premier["alertes_inserees"]
    finally:
        connexion.close()


def test_cli_genere_une_synthese_avec_periode_deduite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Le CLI déduit les bornes de publication et écrit uniquement en temporaire."""
    racine = Path(__file__).resolve().parents[1]
    corpus = racine / "data" / "raw" / "sample_corpus_fictif.json"
    base = tmp_path / "cli.db"
    rapports = tmp_path / "rapports"
    monkeypatch.setattr(
        "sys.argv",
        [
            "pipeline",
            "--corpus",
            str(corpus),
            "--db-path",
            str(base),
            "--generate-synthesis",
            "--reports-dir",
            str(rapports),
        ],
    )

    pipeline.main()

    connexion = sqlite3.connect(base)
    try:
        synthese = connexion.execute(
            "SELECT periode_debut, periode_fin FROM syntheses"
        ).fetchone()
    finally:
        connexion.close()
    assert synthese is not None
    assert synthese[0] <= synthese[1]
    assert list(rapports.glob("synthese_*.md"))
    assert list(rapports.glob("synthese_*.html"))
