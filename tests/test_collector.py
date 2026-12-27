"""Tests hors ligne du collecteur et du rejeu JSON."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.ingestion import collector


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Crée un schéma SQLite temporaire conforme au contrat de l’architecture."""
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
        """
    )
    connexion.close()
    return chemin


def _compter(db_path: Path, table: str) -> int:
    """Compte les lignes d’une table de test."""
    connexion = sqlite3.connect(db_path)
    try:
        return int(connexion.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        connexion.close()


def test_dedoublonnage_par_contenu_normalise(db_path: Path) -> None:
    """Un contenu identique après normalisation ne crée pas de version."""
    premier = collector.ingest_document(
        {
            "source": "AGENCE",
            "url": "https://example.invalid/avis-1",
            "contenu": "<p>Texte fictif</p>",
        },
        db_path,
    )
    second = collector.ingest_document(
        {
            "source": "AGENCE",
            "url": "https://example.invalid/avis-1",
            "contenu": " Texte   fictif ",
        },
        db_path,
    )

    assert premier.statut == "nouveau"
    assert second.statut == "identique"
    assert second.inchanges == 1
    assert second.version_id == premier.version_id
    assert _compter(db_path, "document_versions") == 1


@pytest.mark.parametrize("url", ["javascript:alert(1)", "data:text/plain,faux"])
def test_url_non_http_est_refusee_a_l_ingestion(db_path: Path, url: str) -> None:
    """Le collecteur n’enregistre pas d’URL non HTTP(S)."""
    with pytest.raises(ValueError, match="URL HTTP"):
        collector.ingest_document(
            {"source": "SOURCE_FICTIVE", "url": url, "contenu": "Texte fictif."},
            db_path,
        )


def test_flux_rss_non_http_est_refuse_avant_requete() -> None:
    """Une URL de flux dangereuse est rejetée avant tout accès réseau."""
    with pytest.raises(ValueError, match="URL HTTP"):
        collector.fetch_rss_feed("javascript:alert(1)", "SOURCE_FICTIVE")


def test_une_modification_cree_une_paire_de_versions(db_path: Path) -> None:
    """Un contenu modifié crée la version suivante et retourne les deux IDs."""
    avant = collector.ingest_document(
        {
            "source": "BOFIP",
            "url": "https://example.invalid/document-2",
            "contenu": "Exemple fictif avant.",
        },
        db_path,
    )
    apres = collector.ingest_document(
        {
            "source": "BOFIP",
            "url": "https://example.invalid/document-2",
            "contenu": "Exemple fictif après.",
        },
        db_path,
    )

    assert apres.statut == "modifie"
    assert apres.version_pair == (avant.version_id, apres.version_id)
    assert _compter(db_path, "document_versions") == 2


def test_parsing_rss_xml_local() -> None:
    """Le parsing local extrait les métadonnées et retire le balisage HTML."""
    xml = b"""<?xml version="1.0"?>
    <rss version="2.0"><channel><title>Flux fictif</title>
      <item><title>Publication fictive</title>
        <link>https://example.invalid/rss/1</link>
        <pubDate>Thu, 01 Jan 2026 00:00:00 GMT</pubDate>
        <description>&lt;p&gt;Texte &lt;b&gt;fictif&lt;/b&gt;.&lt;/p&gt;</description>
      </item>
    </channel></rss>"""

    publications = collector.parse_rss_content(xml, "AGENCE")

    assert len(publications) == 1
    assert publications[0].source == "AGENCE"
    assert publications[0].url == "https://example.invalid/rss/1"
    assert publications[0].date_publication == "2026-01-01T00:00:00Z"
    assert publications[0].contenu == "Texte fictif ."


def test_sources_live_absentes_sont_ignorees(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sans configuration, aucun appel réseau n’est effectué."""
    for variable in (
        "BOFIP_RSS_URL",
        "LEGIFRANCE_CLIENT_ID",
        "LEGIFRANCE_CLIENT_SECRET",
        "LEGIFRANCE_API_BASE_URL",
        "LEGIFRANCE_OAUTH_URL",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(collector, "BOFIP_RSS_URL", "")
    monkeypatch.setattr(collector, "LEGIFRANCE_CLIENT_ID", "")
    monkeypatch.setattr(collector, "LEGIFRANCE_CLIENT_SECRET", "")
    monkeypatch.setattr(collector, "LEGIFRANCE_API_BASE_URL", "")
    monkeypatch.setattr(collector, "LEGIFRANCE_OAUTH_URL", "")

    client = collector.LegifranceClient()
    assert collector.collect_live(tmp_path / "veille.db") == {}
    assert client.fetch_and_ingest(
        "endpoint-fourni-par-l-integrateur",
        lambda payload: [],
        tmp_path / "veille.db",
    ) == []
    assert not (tmp_path / "veille.db").exists()


def test_replay_cree_deux_versions_depuis_texte_avant_apres(
    db_path: Path,
    tmp_path: Path,
) -> None:
    """Le mode replay versionne d’abord le texte antérieur, puis le nouveau."""
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps(
            {
                "avertissement": "Exemple entièrement fictif.",
                "exemples": [
                    {
                        "source": "LEGIFRANCE",
                        "url": "https://example.invalid/replay/1",
                        "titre": "Document fictif",
                        "date_publication": "2026-01-01",
                        "texte_avant": "Version fictive avant.",
                        "texte_apres": "Version fictive après.",
                        "fictif": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    resultats = collector.ingest_from_json(corpus, db_path)

    assert [resultat.statut for resultat in resultats] == ["nouveau", "modifie"]
    assert resultats[1].version_pair == (
        resultats[0].version_id,
        resultats[1].version_id,
    )
    assert _compter(db_path, "document_versions") == 2
