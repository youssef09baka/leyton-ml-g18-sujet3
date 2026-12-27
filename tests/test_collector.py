"""Tests hors ligne du collecteur et du rejeu JSON."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pytest

from src.ingestion import collector
from src.ingestion.collector import AdapterOutcome, BaseSourceAdapter
from src.ingestion.db import get_connection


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


def _source(
    source_id: str,
    type_source: str = "web",
    **surcharges: Any,
) -> dict[str, Any]:
    """Construit une définition complète de source fictive pour les tests."""
    source: dict[str, Any] = {
        "id": source_id,
        "nom": f"Source fictive {source_id}",
        "type": type_source,
        "enabled": True,
        "url": f"https://example.invalid/{source_id}",
        "path": "",
        "frequence": "quotidien",
        "statut_reglementaire": "EN_VIGUEUR",
        "robots_check": True,
        "cgu_verifiees": True,
        "selector_css": "",
    }
    source.update(surcharges)
    return source


def _ecrire_registre(tmp_path: Path, sources: list[dict[str, Any]]) -> Path:
    """Écrit un registre JSON uniquement dans le répertoire temporaire."""
    chemin = tmp_path / "sources.json"
    chemin.write_text(
        json.dumps({"schema_version": 1, "sources": sources}),
        encoding="utf-8",
    )
    return chemin


class _AdaptateurFixe(BaseSourceAdapter):
    """Adaptateur de test dont le résultat est fourni sans accès réseau."""

    def __init__(
        self,
        resultat: AdapterOutcome | None = None,
        erreur: Exception | None = None,
    ) -> None:
        self.resultat = resultat or AdapterOutcome("OK")
        self.erreur = erreur
        self.appels: list[str] = []

    def fetch(
        self,
        source: Mapping[str, Any],
        state: Mapping[str, Any] | None,
        *,
        snapshots_dir: Path | None = None,
    ) -> AdapterOutcome:
        self.appels.append(str(source["id"]))
        if self.erreur is not None:
            raise self.erreur
        return self.resultat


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


def test_cgu_non_verifiees_sautent_la_source_sans_appeler_adaptateur(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Une source réseau sans CGU vérifiées ne déclenche aucun accès externe."""
    adaptateur = _AdaptateurFixe()
    monkeypatch.setitem(collector.ADAPTER_REGISTRY, "web", adaptateur)
    registre = _ecrire_registre(
        tmp_path,
        [_source("web-inconnu", cgu_verifiees=False)],
    )
    base = tmp_path / "veille.db"

    rapport = collector.run_configured_ingestion(registre, base)

    assert adaptateur.appels == []
    assert rapport["resultats"][0]["status"] == "SKIPPED"
    assert "CGU non vérifiées" in rapport["resultats"][0]["message"]
    assert collector_scheduler_state(base, "web-inconnu")["last_status"] == "SKIPPED"


def collector_scheduler_state(db_path: Path, source_id: str) -> dict[str, Any]:
    """Lit l’état technique via une connexion de test temporaire."""
    connexion = get_connection(db_path)
    try:
        connexion.row_factory = sqlite3.Row
        ligne = connexion.execute(
            "SELECT * FROM source_sync_state WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        assert ligne is not None
        return dict(ligne)
    finally:
        connexion.close()


def test_statut_not_modified_persiste_etag_sans_creer_de_document(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Un adaptateur conditionnel peut déclarer une réponse HTTP 304."""
    adaptateur = _AdaptateurFixe(
        AdapterOutcome(
            "NOT_MODIFIED",
            etag='"revision-1"',
            last_modified="Sat, 26 Dec 2026 00:00:00 GMT",
            http_status=304,
        )
    )
    monkeypatch.setitem(collector.ADAPTER_REGISTRY, "rss", adaptateur)
    registre = _ecrire_registre(
        tmp_path,
        [_source("flux-fictif", "rss")],
    )
    base = tmp_path / "veille.db"

    rapport = collector.run_configured_ingestion(registre, base)

    assert rapport["resultats"][0]["status"] == "NOT_MODIFIED"
    etat = collector_scheduler_state(base, "flux-fictif")
    assert etat["etag"] == '"revision-1"'
    assert etat["last_status"] == "NOT_MODIFIED"
    assert _compter(base, "documents") == 0


def test_source_non_echue_ne_decale_pas_son_echeancier(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Un filtrage due-only ne réinitialise pas l’heure de dernière vérification."""
    from src.ingestion.scheduler import (
        get_source_sync_state,
        record_sync_result,
    )

    adaptateur = _AdaptateurFixe()
    monkeypatch.setitem(collector.ADAPTER_REGISTRY, "web", adaptateur)
    base = tmp_path / "veille.db"
    derniere_verification = datetime.now(timezone.utc)
    record_sync_result(
        base,
        "source-recente",
        "web",
        "quotidien",
        "OK",
        now=derniere_verification,
    )
    registre = _ecrire_registre(
        tmp_path,
        [_source("source-recente")],
    )

    rapport = collector.run_configured_ingestion(
        registre,
        base,
        due_only=True,
    )

    assert adaptateur.appels == []
    assert rapport["resultats"][0]["status"] == "SKIPPED"
    etat = get_source_sync_state(base, "source-recente")
    assert etat is not None
    assert etat["last_checked_at"] == derniere_verification.isoformat()


def test_piste_sans_identifiants_est_skipped_sans_requete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """L’absence de secrets PISTE est un statut explicite et sans réseau."""
    for variable in (
        "PISTE_CLIENT_ID",
        "PISTE_CLIENT_SECRET",
        "PISTE_API_BASE_URL",
        "PISTE_OAUTH_URL",
        "PISTE_API_ENDPOINT",
        "LEGIFRANCE_CLIENT_ID",
        "LEGIFRANCE_CLIENT_SECRET",
        "LEGIFRANCE_API_BASE_URL",
        "LEGIFRANCE_OAUTH_URL",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(
        collector.requests,
        "post",
        lambda *args, **kwargs: pytest.fail("Aucun appel OAuth n’est attendu."),
    )
    monkeypatch.setattr(
        collector.requests,
        "get",
        lambda *args, **kwargs: pytest.fail("Aucun appel API n’est attendu."),
    )
    registre = _ecrire_registre(
        tmp_path,
        [_source("api-fictive", "api")],
    )

    rapport = collector.run_configured_ingestion(
        registre,
        tmp_path / "veille.db",
    )

    assert rapport["resultats"][0]["status"] == "SKIPPED"
    assert "Identifiants PISTE" in rapport["resultats"][0]["message"]


def test_panne_d_une_source_n_interrompt_pas_les_suivantes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """L’erreur d’un adaptateur est isolée et l’autre source est persistée."""

    class AdaptateurParSource(BaseSourceAdapter):
        """Simule une panne indépendante de la source saine."""

        def fetch(
            self,
            source: Mapping[str, Any],
            state: Mapping[str, Any] | None,
            *,
            snapshots_dir: Path | None = None,
        ) -> AdapterOutcome:
            if source["id"] == "source-en-panne":
                raise RuntimeError("Panne fictive.")
            return AdapterOutcome(
                "OK",
                documents=(
                    {
                        "url": source["url"],
                        "titre": "Document fictif",
                        "date_publication": "2026-01-01",
                        "contenu_texte": "Texte fictif vérifiable.",
                    },
                ),
            )

    monkeypatch.setitem(
        collector.ADAPTER_REGISTRY,
        "web",
        AdaptateurParSource(),
    )
    registre = _ecrire_registre(
        tmp_path,
        [
            _source("source-en-panne"),
            _source("source-saine"),
        ],
    )

    rapport = collector.run_configured_ingestion(
        registre,
        tmp_path / "veille.db",
        snapshots_dir=tmp_path / "snapshots",
    )

    assert [ligne["status"] for ligne in rapport["resultats"]] == ["ERROR", "OK"]
    assert _compter(tmp_path / "veille.db", "documents") == 1


def test_snapshot_puis_replay_est_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Un snapshot sauvegardé se rejoue sans ajouter de version en double."""
    adaptateur = _AdaptateurFixe(
        AdapterOutcome(
            "OK",
            documents=(
                {
                    "source": "SOURCE_FICTIVE",
                    "url": "https://example.invalid/document-fictif",
                    "titre": "Document fictif",
                    "date_publication": "2026-01-01",
                    "contenu_texte": "Contenu fictif à rejouer.",
                },
            ),
        )
    )
    monkeypatch.setitem(collector.ADAPTER_REGISTRY, "web", adaptateur)
    snapshots = tmp_path / "snapshots"
    base = tmp_path / "veille.db"
    registre_web = _ecrire_registre(tmp_path, [_source("meme-source")])

    collecte = collector.run_configured_ingestion(
        registre_web,
        base,
        snapshots_dir=snapshots,
    )
    assert collecte["resultats"][0]["status"] == "OK"
    chemin_snapshot = Path(collecte["resultats"][0]["snapshot"])
    assert chemin_snapshot.is_file()

    source_replay = _source("meme-source", "replay", url="", path="")
    registre_replay = _ecrire_registre(tmp_path, [source_replay])
    premier_replay = collector.run_configured_ingestion(
        registre_replay,
        base,
        snapshots_dir=snapshots,
    )
    second_replay = collector.run_configured_ingestion(
        registre_replay,
        base,
        snapshots_dir=snapshots,
    )

    assert premier_replay["resultats"][0]["status"] == "OK"
    assert second_replay["resultats"][0]["ingestions"] == ["identique"]
    assert _compter(base, "documents") == 1
    assert _compter(base, "document_versions") == 1


def test_cli_dry_run_ne_commence_aucune_collecte(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Le drapeau CLI dry-run n’appelle aucun adaptateur et ne crée pas la base."""
    adaptateur = _AdaptateurFixe(
        erreur=AssertionError("Le dry-run ne doit pas appeler l’adaptateur.")
    )
    monkeypatch.setitem(collector.ADAPTER_REGISTRY, "web", adaptateur)
    registre = _ecrire_registre(tmp_path, [_source("source-simulation")])
    base = tmp_path / "aucune-base.db"
    snapshots = tmp_path / "aucun-snapshot"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collector",
            "--config",
            str(registre),
            "--db-path",
            str(base),
            "--snapshots-dir",
            str(snapshots),
            "--dry-run",
        ],
    )

    collector.main()
    rapport = json.loads(capsys.readouterr().out)

    assert adaptateur.appels == []
    assert rapport["dry_run"] is True
    assert rapport["resultats"][0]["status"] == "SKIPPED"
    assert not base.exists()
    assert not snapshots.exists()
