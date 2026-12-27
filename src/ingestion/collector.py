"""Collecte prudente et persistance des publications de veille."""

from __future__ import annotations

import argparse
import importlib
import hashlib
import inspect
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence, cast
from urllib.parse import urljoin, urlparse

import requests
from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
USER_AGENT = os.getenv(
    "COLLECTOR_USER_AGENT",
    "G18-CIR-CII-Veille/1.0 (collecte respectueuse des CGU)",
)
DB_PATH = os.getenv("DB_PATH") or "data/veille.db"
LEGIFRANCE_CLIENT_ID = os.getenv(
    "PISTE_CLIENT_ID",
    os.getenv("LEGIFRANCE_CLIENT_ID", ""),
)
LEGIFRANCE_CLIENT_SECRET = os.getenv(
    "PISTE_CLIENT_SECRET",
    os.getenv("LEGIFRANCE_CLIENT_SECRET", ""),
)
LEGIFRANCE_ENV = os.getenv("LEGIFRANCE_ENV", "sandbox")
LEGIFRANCE_API_BASE_URL = os.getenv(
    "PISTE_API_BASE_URL",
    os.getenv("LEGIFRANCE_API_BASE_URL", ""),
)
LEGIFRANCE_OAUTH_URL = os.getenv(
    "PISTE_OAUTH_URL",
    os.getenv("LEGIFRANCE_OAUTH_URL", ""),
)
BOFIP_RSS_URL = os.getenv("BOFIP_RSS_URL", "")
COLLECTION_DELAY_SECONDS = float(
    os.getenv(
        "COLLECTOR_MIN_DELAY_S",
        os.getenv("COLLECTION_DELAY_SECONDS", "2.0"),
    )
)
TIMEOUT_SECONDS = float(os.getenv("COLLECTOR_TIMEOUT_S", "15.0"))
RETRY_LIMIT = 2
SOURCE_TYPES = {"web", "pdf", "api", "rss", "replay"}
SYNC_STATUSES = {"OK", "NOT_MODIFIED", "SKIPPED", "BLOCKED", "ERROR"}


@dataclass(frozen=True)
class Publication:
    """Publication source prête à être persistée."""

    source: str
    url: str
    titre: str
    date_publication: str | None
    contenu: str
    format_source: str


@dataclass(frozen=True)
class IngestionResult:
    """Résultat explicite de l’insertion d’une publication ou d’une version."""

    statut: Literal["nouveau", "modifie", "identique"]
    document_id: int
    version_id: int
    version_pair: tuple[int, int] | None
    inchanges: int


@dataclass(frozen=True)
class SourceDocument:
    """Document normalisé retourné par un adaptateur de source."""

    source: str
    url: str
    date_publication: str | None
    titre: str
    contenu_texte: str
    hash_sha256: str
    statut_reglementaire: str | None = None
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class AdapterOutcome:
    """Résultat uniforme d’un adaptateur, sans dépendance à sa source."""

    status: Literal["OK", "NOT_MODIFIED", "SKIPPED", "BLOCKED", "ERROR"]
    documents: tuple[Mapping[str, Any], ...] = ()
    etag: str | None = None
    last_modified: str | None = None
    http_status: int | None = None
    error: str | None = None
    health_warning: str | None = None


class BaseSourceAdapter:
    """Contrat minimal commun aux adaptateurs d’ingestion."""

    def fetch(
        self,
        source: Mapping[str, Any],
        state: Mapping[str, Any] | None,
        *,
        snapshots_dir: Path | None = None,
    ) -> AdapterOutcome:
        """Récupère les documents d’une source donnée."""
        raise NotImplementedError


def _normaliser(texte: str) -> str:
    """Normalise le texte avec la fonction commune du moteur de diff."""
    from src.diff.diff_engine import normalize_text

    return normalize_text(texte)


def _connexion(db_path: str | Path | None):
    """Ouvre SQLite en activant les clés étrangères à chaque connexion."""
    import sqlite3

    chemin = str(db_path or DB_PATH)
    if chemin != ":memory:":
        Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    connexion = sqlite3.connect(chemin)
    connexion.execute("PRAGMA foreign_keys = ON")
    return connexion


def _horodatage_utc() -> str:
    """Retourne un horodatage ISO 8601 UTC."""
    return datetime.now(timezone.utc).isoformat()


def _nettoyer_html(contenu: str) -> str:
    """Supprime les balises HTML sans télécharger de ressource externe."""
    from bs4 import BeautifulSoup

    return BeautifulSoup(contenu, "html.parser").get_text(" ", strip=True)


def _empreinte(texte: str) -> str:
    """Calcule le SHA-256 du contenu normalisé."""
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()


def _url_http_valide(url: str) -> bool:
    """Vérifie qu’une URL de publication utilise HTTP(S) et un hôte."""
    try:
        analysee = urlparse(url.strip())
    except ValueError:
        return False
    return (
        analysee.scheme.lower() in {"http", "https"}
        and bool(analysee.netloc)
        and analysee.username is None
        and analysee.password is None
    )


def _publication_depuis_mapping(
    valeur: Publication | Mapping[str, Any],
) -> Publication:
    """Valide et convertit un dictionnaire au contrat Publication."""
    if isinstance(valeur, Publication):
        publication = valeur
    else:
        try:
            publication = Publication(
                source=str(valeur["source"]),
                url=str(valeur["url"]),
                titre=str(valeur.get("titre") or ""),
                date_publication=(
                    str(valeur["date_publication"])
                    if valeur.get("date_publication")
                    else None
                ),
                contenu=str(
                    valeur.get(
                        "contenu",
                        valeur.get("texte", valeur.get("texte_apres", "")),
                    )
                ),
                format_source=str(valeur.get("format_source") or "inconnu"),
            )
        except KeyError as erreur:
            raise ValueError(
                "Une publication doit contenir au minimum source et url."
            ) from erreur
    if not publication.source.strip() or not publication.url.strip():
        raise ValueError("La source et l’URL d’une publication sont obligatoires.")
    if not _url_http_valide(publication.url):
        raise ValueError("L’URL d’une publication doit être une URL HTTP(S) valide.")
    return publication


def ingest_document(
    publication: Publication | Mapping[str, Any],
    db_path: str | Path | None = None,
) -> IngestionResult:
    """Déduplique une publication et ajoute une version si son contenu change.

    Le schéma attendu est celui de `src/ingestion/db.py`. Un retour à un contenu
    historique est signalé explicitement, car le contrat SQLite rend
    l’empreinte unique par document.
    """
    import sqlite3

    document = _publication_depuis_mapping(publication)
    contenu_normalise = _normaliser(document.contenu)
    empreinte = _empreinte(contenu_normalise)
    collecte = _horodatage_utc()
    connexion = _connexion(db_path)
    try:
        with connexion:
            existant = connexion.execute(
                """
                SELECT id, source FROM documents WHERE url = ?
                """,
                (document.url,),
            ).fetchone()
            if existant is None:
                curseur = connexion.execute(
                    """
                    INSERT INTO documents (
                        source, url, titre, date_publication,
                        date_premiere_collecte, date_derniere_collecte
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document.source,
                        document.url,
                        document.titre,
                        document.date_publication,
                        collecte,
                        collecte,
                    ),
                )
                document_id = int(curseur.lastrowid)
                version_id = _ajouter_version(
                    connexion, document_id, document, contenu_normalise, empreinte, collecte
                )
                return IngestionResult(
                    "nouveau", document_id, version_id, None, 0
                )

            document_id = int(existant[0])
            if str(existant[1]) != document.source:
                raise ValueError(
                    "L’URL existe déjà pour une autre source dans le schéma SQLite."
                )
            derniere = connexion.execute(
                """
                SELECT id, empreinte_contenu FROM document_versions
                WHERE document_id = ?
                ORDER BY numero_version DESC LIMIT 1
                """,
                (document_id,),
            ).fetchone()
            connexion.execute(
                """
                UPDATE documents SET date_derniere_collecte = ?
                WHERE id = ?
                """,
                (collecte, document_id),
            )
            if derniere is not None and str(derniere[1]) == empreinte:
                return IngestionResult(
                    "identique", document_id, int(derniere[0]), None, 1
                )
            historique = connexion.execute(
                """
                SELECT id FROM document_versions
                WHERE document_id = ? AND empreinte_contenu = ?
                """,
                (document_id, empreinte),
            ).fetchone()
            if historique is not None:
                raise sqlite3.IntegrityError(
                    "Le contenu revient à une version historique ; "
                    "le schéma impose une empreinte unique par document."
                )
            version_id = _ajouter_version(
                connexion, document_id, document, contenu_normalise, empreinte, collecte
            )
            return IngestionResult(
                "modifie",
                document_id,
                version_id,
                (int(derniere[0]), version_id) if derniere else None,
                0,
            )
    finally:
        connexion.close()


def _ajouter_version(
    connexion: Any,
    document_id: int,
    publication: Publication,
    contenu_normalise: str,
    empreinte: str,
    collecte: str,
) -> int:
    """Insère une version immuable et renvoie son identifiant."""
    numero = int(
        connexion.execute(
            """
            SELECT COALESCE(MAX(numero_version), 0) + 1
            FROM document_versions WHERE document_id = ?
            """,
            (document_id,),
        ).fetchone()[0]
    )
    curseur = connexion.execute(
        """
        INSERT INTO document_versions (
            document_id, numero_version, date_collecte, contenu_brut,
            contenu_normalise, empreinte_contenu, format_source
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            document_id,
            numero,
            collecte,
            publication.contenu,
            contenu_normalise,
            empreinte,
            publication.format_source,
        ),
    )
    return int(curseur.lastrowid)


def _requete_avec_reprises(
    appel: Callable[[], requests.Response],
    *,
    retries: int = RETRY_LIMIT,
    delay_seconds: float = COLLECTION_DELAY_SECONDS,
    allow_not_modified: bool = False,
) -> requests.Response:
    """Effectue une requête avec un nombre limité de reprises temporaires."""
    for tentative in range(retries + 1):
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        try:
            reponse = appel()
        except requests.RequestException:
            if tentative >= retries:
                raise
            continue
        statut = reponse.status_code
        if allow_not_modified and statut == 304:
            return reponse
        temporaire = statut == 429 or 500 <= statut <= 599
        if temporaire and tentative < retries:
            continue
        reponse.raise_for_status()
        return reponse
    raise RuntimeError("La requête a dépassé le nombre maximal de reprises.")


def parse_rss_content(
    contenu_xml: bytes | str,
    source_label: str,
) -> list[Publication]:
    """Convertit un flux RSS/XML fourni localement en publications nettoyées."""
    import feedparser

    flux = feedparser.parse(contenu_xml)
    publications: list[Publication] = []
    for entree in flux.entries:
        url = str(entree.get("link") or "").strip()
        if not url:
            LOGGER.warning("Entrée RSS ignorée : URL de publication absente.")
            continue
        contenu_html = ""
        contenus = entree.get("content") or []
        if contenus:
            contenu_html = str(contenus[0].get("value") or "")
        if not contenu_html:
            contenu_html = str(entree.get("summary") or "")
        date_parsee = entree.get("published_parsed") or entree.get("updated_parsed")
        if date_parsee:
            date_publication = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", date_parsee
            )
        else:
            date_brute = str(
                entree.get("published") or entree.get("updated") or ""
            ).strip()
            try:
                date_publication = (
                    datetime.fromisoformat(
                        date_brute.replace("Z", "+00:00")
                    ).isoformat()
                    if date_brute
                    else None
                )
            except ValueError:
                LOGGER.warning(
                    "Date de publication RSS non interprétable pour %s.",
                    url,
                )
                date_publication = None
        publications.append(
            Publication(
                source=source_label,
                url=url,
                titre=str(entree.get("title") or "").strip(),
                date_publication=date_publication,
                contenu=_nettoyer_html(contenu_html),
                format_source="RSS",
            )
        )
    if getattr(flux, "bozo", False) and not publications:
        raise ValueError("Le contenu RSS/XML est invalide ou illisible.")
    return publications


def fetch_rss_feed(
    feed_url: str,
    source_label: str,
    db_path: str | Path | None = None,
    *,
    timeout: float = TIMEOUT_SECONDS,
    retries: int = RETRY_LIMIT,
    delay_seconds: float = COLLECTION_DELAY_SECONDS,
) -> list[IngestionResult]:
    """Télécharge un flux RSS déclaré en configuration puis persiste ses entrées."""
    if not feed_url.strip():
        LOGGER.warning("Flux RSS ignoré : URL non configurée.")
        return []
    if not _url_http_valide(feed_url):
        raise ValueError("L’URL du flux RSS doit être une URL HTTP(S) valide.")
    reponse = _requete_avec_reprises(
        lambda: requests.get(
            feed_url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        ),
        retries=retries,
        delay_seconds=delay_seconds,
    )
    publications = parse_rss_content(reponse.content, source_label)
    return [ingest_document(publication, db_path) for publication in publications]


class LegifranceClient:
    """Client OAuth2 PISTE sans endpoint implicite ni secret journalisé."""

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        api_base_url: str | None = None,
        oauth_url: str | None = None,
        *,
        timeout: float = TIMEOUT_SECONDS,
        delay_seconds: float = COLLECTION_DELAY_SECONDS,
    ) -> None:
        """Initialise le client à partir des variables d’environnement."""
        self.client_id = client_id if client_id is not None else LEGIFRANCE_CLIENT_ID
        self.client_secret = (
            client_secret if client_secret is not None else LEGIFRANCE_CLIENT_SECRET
        )
        self.api_base_url = (
            api_base_url if api_base_url is not None else LEGIFRANCE_API_BASE_URL
        )
        self.oauth_url = oauth_url if oauth_url is not None else LEGIFRANCE_OAUTH_URL
        self.timeout = timeout
        self.delay_seconds = delay_seconds
        self._access_token: str | None = None
        self.last_http_status: int | None = None
        self.last_etag: str | None = None
        self.last_modified: str | None = None

    @property
    def is_configured(self) -> bool:
        """Indique si les identifiants et les deux endpoints sont fournis."""
        return bool(
            self.client_id
            and self.client_secret
            and self.api_base_url
            and _url_http_valide(self.api_base_url)
            and self.oauth_url
            and _url_http_valide(self.oauth_url)
        )

    def authenticate(self) -> str | None:
        """Obtient un jeton OAuth2 uniquement si la configuration est complète."""
        if not self.is_configured:
            LOGGER.warning(
                "Légifrance/PISTE ignoré : identifiants et endpoints à configurer."
            )
            return None
        reponse = _requete_avec_reprises(
            lambda: requests.post(
                self.oauth_url,
                data={"grant_type": "client_credentials"},
                auth=(self.client_id, self.client_secret),
                headers={"User-Agent": USER_AGENT},
                timeout=self.timeout,
            ),
            delay_seconds=self.delay_seconds,
        )
        jeton = reponse.json().get("access_token")
        if not isinstance(jeton, str) or not jeton:
            raise ValueError("La réponse OAuth2 ne contient pas de jeton exploitable.")
        self._access_token = jeton
        return jeton

    def request(
        self,
        endpoint: str,
        params: Mapping[str, str] | None = None,
        conditional_headers: Mapping[str, str] | None = None,
    ) -> Any | None:
        """Appelle un endpoint explicitement fourni par l’intégrateur."""
        if not self.is_configured:
            LOGGER.warning(
                "Appel Légifrance ignoré : identifiants et endpoints à configurer."
            )
            return None
        if not endpoint.strip():
            raise ValueError("L’endpoint API doit être fourni explicitement.")
        endpoint_parse = urlparse(endpoint)
        if endpoint_parse.scheme or endpoint_parse.netloc:
            raise ValueError("L’endpoint API doit être un chemin relatif.")
        jeton = self._access_token or self.authenticate()
        if jeton is None:
            return None
        url = urljoin(self.api_base_url.rstrip("/") + "/", endpoint.lstrip("/"))
        headers = {
            "Authorization": f"Bearer {jeton}",
            "User-Agent": USER_AGENT,
        }
        headers.update(
            {
                cle: valeur
                for cle, valeur in (conditional_headers or {}).items()
                if cle in {"If-None-Match", "If-Modified-Since"}
            }
        )
        reponse = _requete_avec_reprises(
            lambda: requests.get(
                url,
                params=params,
                headers=headers,
                timeout=self.timeout,
            ),
            delay_seconds=self.delay_seconds,
            allow_not_modified=True,
        )
        self.last_http_status = reponse.status_code
        self.last_etag = reponse.headers.get("ETag")
        self.last_modified = reponse.headers.get("Last-Modified")
        if reponse.status_code == 304:
            return None
        return reponse.json()

    def fetch_and_ingest(
        self,
        endpoint: str,
        parser: Callable[
            [Any], Sequence[Publication | Mapping[str, Any]]
        ],
        db_path: str | Path | None = None,
        params: Mapping[str, str] | None = None,
    ) -> list[IngestionResult]:
        """Applique un parseur métier explicite et renvoie le contrat commun."""
        payload = self.request(endpoint, params)
        if payload is None:
            return []
        publications = parser(payload)
        return [
            ingest_document(publication, db_path)
            for publication in publications
        ]


def ingest_from_json(
    json_path: str | Path,
    db_path: str | Path | None = None,
) -> list[IngestionResult]:
    """Rejoue idempotemment un corpus JSON, en versionnant avant puis après."""
    with Path(json_path).open("r", encoding="utf-8") as fichier:
        donnees: Any = json.load(fichier)
    if isinstance(donnees, list):
        exemples = donnees
    elif isinstance(donnees, dict):
        exemples = donnees.get("exemples", donnees.get("changements"))
    else:
        exemples = None
    if not isinstance(exemples, list):
        raise ValueError(
            "Le JSON doit être une liste ou contenir « exemples » / « changements »."
        )

    resultats: list[IngestionResult] = []
    for index, exemple in enumerate(exemples):
        if not isinstance(exemple, dict):
            raise ValueError(f"L’exemple {index} n’est pas un objet JSON.")
        champs = {
            "source": exemple.get("source"),
            "url": exemple.get("url"),
            "titre": exemple.get("titre", ""),
            "date_publication": exemple.get("date_publication"),
            "format_source": "JSON local",
        }
        avant = exemple.get("texte_avant")
        apres = exemple.get("texte_apres")
        if avant is not None:
            contenu_avant = str(avant)
            contenu_apres = str(apres) if apres is not None else None
            derniere_empreinte = _empreinte_derniere_version(
                str(champs["url"] or ""),
                db_path,
            )
            empreinte_avant = _empreinte(_normaliser(contenu_avant))
            empreinte_apres = (
                _empreinte(_normaliser(contenu_apres))
                if contenu_apres is not None
                else None
            )
            if derniere_empreinte == empreinte_apres and empreinte_apres is not None:
                continue
            if derniere_empreinte not in {None, empreinte_avant}:
                raise ValueError(
                    f"Le replay de l’exemple {index} ne correspond pas à la "
                    "dernière version persistée ; aucune version historique "
                    "n’est rejouée."
                )
            resultats.append(
                ingest_document(
                    {**champs, "contenu": contenu_avant}, db_path
                )
            )
        if apres is not None:
            resultats.append(
                ingest_document(
                    {**champs, "contenu": str(apres)}, db_path
                )
            )
        if avant is None and apres is None:
            contenu = exemple.get("contenu", exemple.get("texte"))
            if contenu is None:
                raise ValueError(
                    f"L’exemple {index} doit contenir un texte à rejouer."
                )
            resultats.append(
                ingest_document({**champs, "contenu": str(contenu)}, db_path)
            )
    return resultats


def _empreinte_derniere_version(
    url: str,
    db_path: str | Path | None,
) -> str | None:
    """Retourne l’empreinte du contenu courant d’une URL si elle existe."""
    connexion = _connexion(db_path)
    try:
        ligne = connexion.execute(
            """
            SELECT dv.empreinte_contenu
            FROM documents AS d
            JOIN document_versions AS dv ON dv.document_id = d.id
            WHERE d.url = ?
            ORDER BY dv.numero_version DESC
            LIMIT 1
            """,
            (url,),
        ).fetchone()
        return str(ligne[0]) if ligne is not None else None
    finally:
        connexion.close()


def collect_live(db_path: str | Path | None = None) -> dict[str, list[IngestionResult]]:
    """Collecte uniquement les sources dont les accès sont explicitement configurés."""
    resultats: dict[str, list[IngestionResult]] = {}
    url_rss = os.getenv("BOFIP_RSS_URL", BOFIP_RSS_URL).strip()
    if url_rss:
        resultats["BOFIP"] = fetch_rss_feed(url_rss, "BOFIP", db_path)
    else:
        LOGGER.warning("BOFiP ignoré : BOFIP_RSS_URL n’est pas configurée.")

    client = LegifranceClient()
    if client.is_configured:
        LOGGER.info(
            "Configuration Légifrance %s détectée ; aucun endpoint métier "
            "n’est appelé sans être fourni explicitement.",
            LEGIFRANCE_ENV,
        )
    else:
        LOGGER.warning(
            "Légifrance/PISTE ignoré : identifiants et endpoints non configurés."
        )
    return resultats


class WebSourceAdapter(BaseSourceAdapter):
    """Délègue le téléchargement Web au module optionnel de la branche."""

    def fetch(
        self,
        source: Mapping[str, Any],
        state: Mapping[str, Any] | None,
        *,
        snapshots_dir: Path | None = None,
    ) -> AdapterOutcome:
        try:
            module = importlib.import_module("src.ingestion.web_scraper")
        except ModuleNotFoundError as erreur:
            if erreur.name == "src.ingestion.web_scraper":
                return AdapterOutcome(
                    "ERROR",
                    error=(
                        "src.ingestion.web_scraper n’est pas encore disponible "
                        "dans cette branche."
                    ),
                )
            raise
        fetcher = getattr(module, "fetch_web_document", None)
        if not callable(fetcher):
            raise AttributeError(
                "src.ingestion.web_scraper doit exposer fetch_web_document."
            )

        signature = inspect.signature(fetcher)
        parametres = list(signature.parameters.values())
        parametres_positionnels = [
            parametre
            for parametre in parametres
            if parametre.kind
            in {
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            }
        ]
        if not parametres_positionnels:
            raise TypeError("fetch_web_document doit recevoir une source ou une URL.")
        premier = parametres_positionnels[0]
        argument = (
            str(source.get("url") or "")
            if premier.name in {"url", "url_source", "adresse"}
            else source
        )
        accepte_kwargs = any(
            parametre.kind == inspect.Parameter.VAR_KEYWORD
            for parametre in parametres
        )
        noms_parametres = set(signature.parameters)
        etag = str(state.get("etag") or "") if state else ""
        modified = str(state.get("last_modified") or "") if state else ""
        en_tetes = {
            cle: valeur
            for cle, valeur in (
                ("If-None-Match", etag),
                ("If-Modified-Since", modified),
            )
            if valeur
        }
        arguments_optionnels: dict[str, Any] = {
            "etag": etag or None,
            "last_modified": modified or None,
            "timeout": TIMEOUT_SECONDS,
            "user_agent": USER_AGENT,
            "selector_css": str(source.get("selector_css") or ""),
            "headers": en_tetes,
        }
        kwargs = {
            cle: valeur
            for cle, valeur in arguments_optionnels.items()
            if accepte_kwargs or cle in noms_parametres
        }
        resultat = fetcher(argument, **kwargs)
        return _outcome_web(resultat)


class PdfSourceAdapter(BaseSourceAdapter):
    """Charge des PDF locaux via le module optionnel de la branche."""

    def fetch(
        self,
        source: Mapping[str, Any],
        state: Mapping[str, Any] | None,
        *,
        snapshots_dir: Path | None = None,
    ) -> AdapterOutcome:
        chemin = str(source.get("path") or "").strip()
        if not chemin:
            return AdapterOutcome("ERROR", error="Le chemin PDF est absent.")
        try:
            module = importlib.import_module("src.ingestion.pdf_loader")
        except ModuleNotFoundError as erreur:
            if erreur.name == "src.ingestion.pdf_loader":
                return AdapterOutcome(
                    "ERROR",
                    error=(
                        "src.ingestion.pdf_loader n’est pas encore disponible "
                        "dans cette branche."
                    ),
                )
            raise
        chargeur = getattr(module, "load_pdf_documents", None)
        if not callable(chargeur):
            raise AttributeError(
                "src.ingestion.pdf_loader doit exposer load_pdf_documents."
            )
        documents = chargeur(chemin)
        if not isinstance(documents, list) or not all(
            isinstance(document, Mapping) for document in documents
        ):
            raise TypeError("load_pdf_documents doit renvoyer une liste de dictionnaires.")
        return AdapterOutcome("OK", tuple(documents))


class RssSourceAdapter(BaseSourceAdapter):
    """Télécharge un flux RSS avec temporisation et requêtes conditionnelles."""

    def fetch(
        self,
        source: Mapping[str, Any],
        state: Mapping[str, Any] | None,
        *,
        snapshots_dir: Path | None = None,
    ) -> AdapterOutcome:
        url = str(source.get("url") or "").strip()
        if not _url_http_valide(url):
            return AdapterOutcome("ERROR", error="L’URL RSS doit être HTTP(S).")
        etag = str(state.get("etag") or "") if state else ""
        modified = str(state.get("last_modified") or "") if state else ""
        headers = {"User-Agent": USER_AGENT}
        if etag:
            headers["If-None-Match"] = etag
        if modified:
            headers["If-Modified-Since"] = modified
        reponse = _requete_avec_reprises(
            lambda: requests.get(
                url,
                headers=headers,
                timeout=TIMEOUT_SECONDS,
            ),
            allow_not_modified=True,
        )
        if reponse.status_code == 304:
            return AdapterOutcome(
                "NOT_MODIFIED",
                etag=reponse.headers.get("ETag") or etag or None,
                last_modified=reponse.headers.get("Last-Modified") or modified or None,
                http_status=304,
            )
        reponse.raise_for_status()
        publications = parse_rss_content(
            reponse.content,
            str(source.get("nom") or source.get("id") or ""),
        )
        documents = tuple(
            {
                "source": publication.source,
                "url": publication.url,
                "date_publication": publication.date_publication,
                "titre": publication.titre,
                "contenu_texte": publication.contenu,
                "hash_sha256": _empreinte(publication.contenu),
                "metadata": {"format_source": "RSS"},
            }
            for publication in publications
        )
        return AdapterOutcome(
            "OK",
            documents,
            etag=reponse.headers.get("ETag"),
            last_modified=reponse.headers.get("Last-Modified"),
            http_status=reponse.status_code,
        )


class PisteSourceAdapter(BaseSourceAdapter):
    """Interroge une API PISTE configurée exclusivement par l’environnement."""

    def fetch(
        self,
        source: Mapping[str, Any],
        state: Mapping[str, Any] | None,
        *,
        snapshots_dir: Path | None = None,
    ) -> AdapterOutcome:
        identifiant = os.getenv("PISTE_CLIENT_ID") or os.getenv(
            "LEGIFRANCE_CLIENT_ID", ""
        )
        secret = os.getenv("PISTE_CLIENT_SECRET") or os.getenv(
            "LEGIFRANCE_CLIENT_SECRET", ""
        )
        base_url = os.getenv("PISTE_API_BASE_URL") or os.getenv(
            "LEGIFRANCE_API_BASE_URL", ""
        )
        oauth_url = os.getenv("PISTE_OAUTH_URL") or os.getenv(
            "LEGIFRANCE_OAUTH_URL", ""
        )
        endpoint = os.getenv("PISTE_API_ENDPOINT", "").strip()
        client = LegifranceClient(
            client_id=identifiant,
            client_secret=secret,
            api_base_url=base_url,
            oauth_url=oauth_url,
        )
        if not client.is_configured or not endpoint:
            return AdapterOutcome(
                "SKIPPED",
                error=(
                    "Identifiants PISTE et endpoints PISTE_API_BASE_URL, "
                    "PISTE_OAUTH_URL et PISTE_API_ENDPOINT à configurer dans .env."
                ),
            )
        etag = str(state.get("etag") or "") if state else ""
        modified = str(state.get("last_modified") or "") if state else ""
        conditional_headers = {
            cle: valeur
            for cle, valeur in (
                ("If-None-Match", etag),
                ("If-Modified-Since", modified),
            )
            if valeur
        }
        payload = client.request(
            endpoint,
            conditional_headers=conditional_headers,
        )
        if client.last_http_status == 304:
            return AdapterOutcome(
                "NOT_MODIFIED",
                etag=client.last_etag or etag or None,
                last_modified=client.last_modified or modified or None,
                http_status=304,
            )
        if payload is None:
            return AdapterOutcome(
                "SKIPPED",
                error="La requête API n’a produit aucune réponse exploitable.",
            )
        elements: Any = payload
        if isinstance(payload, Mapping):
            for cle in ("documents", "results", "items", "data"):
                if isinstance(payload.get(cle), list):
                    elements = payload[cle]
                    break
        if isinstance(elements, Mapping):
            elements = [elements]
        if not isinstance(elements, list) or not all(
            isinstance(element, Mapping) for element in elements
        ):
            raise ValueError("La réponse API ne contient pas une liste de documents.")
        return AdapterOutcome(
            "OK",
            tuple(elements),
            etag=client.last_etag,
            last_modified=client.last_modified,
            http_status=client.last_http_status,
        )


class ReplaySourceAdapter(BaseSourceAdapter):
    """Relit un snapshot JSON local sans effectuer d’appel réseau."""

    def fetch(
        self,
        source: Mapping[str, Any],
        state: Mapping[str, Any] | None,
        *,
        snapshots_dir: Path | None = None,
    ) -> AdapterOutcome:
        chemin_config = str(source.get("path") or "").strip()
        if chemin_config:
            chemin = Path(chemin_config)
        else:
            if snapshots_dir is None:
                return AdapterOutcome(
                    "ERROR",
                    error="Aucun chemin ni répertoire de snapshots n’est configuré.",
                )
            prefixe = _nom_snapshot(str(source["id"])) + "_"
            fichiers = sorted(snapshots_dir.glob(f"{prefixe}*.json"))
            if not fichiers:
                return AdapterOutcome(
                    "ERROR",
                    error=f"Aucun snapshot trouvé pour la source {source['id']!r}.",
                )
            chemin = fichiers[-1]
        if not chemin.is_absolute() and snapshots_dir is not None:
            candidat_snapshots = snapshots_dir / chemin
            if candidat_snapshots.is_file():
                chemin = candidat_snapshots
        with chemin.open("r", encoding="utf-8") as fichier:
            snapshot: Any = json.load(fichier)
        documents = snapshot.get("documents") if isinstance(snapshot, Mapping) else None
        if not isinstance(documents, list) or not all(
            isinstance(document, Mapping) for document in documents
        ):
            raise ValueError("Le snapshot doit contenir une liste « documents ».")
        return AdapterOutcome(
            "OK",
            tuple(documents),
            etag=snapshot.get("etag"),
            last_modified=snapshot.get("last_modified"),
        )


def _outcome_web(resultat: Any) -> AdapterOutcome:
    """Convertit le dictionnaire du scraper vers le contrat d’adaptateur."""
    if not isinstance(resultat, Mapping):
        raise TypeError("fetch_web_document doit renvoyer un dictionnaire.")
    statut = str(resultat.get("status") or "OK").upper().replace("-", "_")
    code_http = resultat.get("http_status")
    if code_http == 304:
        statut = "NOT_MODIFIED"
    aliases = {"NOTMODIFIED": "NOT_MODIFIED", "UNCHANGED": "NOT_MODIFIED"}
    statut = aliases.get(statut, statut)
    if statut not in SYNC_STATUSES:
        raise ValueError(f"Statut Web inconnu : {statut!r}.")
    document = resultat.get("document")
    documents_bruts = resultat.get("documents")
    if isinstance(documents_bruts, list):
        documents = tuple(
            element for element in documents_bruts if isinstance(element, Mapping)
        )
        if len(documents) != len(documents_bruts):
            raise TypeError("Les documents du scraper doivent être des dictionnaires.")
    elif isinstance(document, Mapping):
        documents = (document,)
    elif document is None:
        documents = ()
    else:
        raise TypeError("Le champ document du scraper doit être un dictionnaire.")
    return AdapterOutcome(
        status=cast(
            Literal["OK", "NOT_MODIFIED", "SKIPPED", "BLOCKED", "ERROR"],
            statut,
        ),
        documents=documents,
        etag=resultat.get("etag"),
        last_modified=resultat.get("last_modified"),
        http_status=code_http,
        error=resultat.get("error"),
        health_warning=resultat.get("health_warning"),
    )


ADAPTER_REGISTRY: dict[str, BaseSourceAdapter] = {
    "web": WebSourceAdapter(),
    "pdf": PdfSourceAdapter(),
    "api": PisteSourceAdapter(),
    "rss": RssSourceAdapter(),
    "replay": ReplaySourceAdapter(),
}


def register_source_adapter(type_source: str, adapter: BaseSourceAdapter) -> None:
    """Enregistre ou remplace l’adaptateur d’un type de source."""
    if type_source not in SOURCE_TYPES:
        raise ValueError(f"Type de source inconnu : {type_source!r}.")
    ADAPTER_REGISTRY[type_source] = adapter


def _charger_configuration(chemin: str | Path) -> list[dict[str, Any]]:
    """Charge et valide le registre de sources JSON."""
    with Path(chemin).open("r", encoding="utf-8") as fichier:
        configuration: Any = json.load(fichier)
    sources = (
        configuration.get("sources")
        if isinstance(configuration, Mapping)
        else None
    )
    if not isinstance(sources, list):
        raise ValueError("Le registre doit contenir une liste « sources ».")
    frequences = {
        "quotidien",
        "hebdomadaire",
        "mensuel",
        "trimestriel",
        "annuel",
    }
    statuts_reglementaires = {
        "EN_VIGUEUR",
        "ADOPTE_A_VENIR",
        "PROJET_PROSPECTIF",
    }
    resultats: list[dict[str, Any]] = []
    identifiants: set[str] = set()
    for index, valeur in enumerate(sources):
        if not isinstance(valeur, dict):
            raise ValueError(f"La source d’index {index} doit être un objet.")
        source = dict(valeur)
        identifiant = source.get("id")
        if not isinstance(identifiant, str) or not identifiant.strip():
            raise ValueError(f"La source d’index {index} doit avoir un id.")
        if identifiant in identifiants:
            raise ValueError(f"L’identifiant de source {identifiant!r} est dupliqué.")
        identifiants.add(identifiant)
        if source.get("type") not in SOURCE_TYPES:
            raise ValueError(f"Type de source invalide pour {identifiant!r}.")
        if not isinstance(source.get("enabled"), bool):
            raise ValueError(f"Le champ enabled doit être booléen pour {identifiant!r}.")
        if source.get("frequence") not in frequences:
            raise ValueError(f"Fréquence invalide pour {identifiant!r}.")
        if source.get("statut_reglementaire") not in statuts_reglementaires:
            raise ValueError(
                f"Statut réglementaire invalide pour {identifiant!r}."
            )
        for champ_booleen in ("robots_check", "cgu_verifiees"):
            if not isinstance(source.get(champ_booleen), bool):
                raise ValueError(
                    f"Le champ {champ_booleen} doit être booléen pour {identifiant!r}."
                )
        source.setdefault("nom", identifiant)
        source.setdefault("url", "")
        source.setdefault("path", "")
        source.setdefault("selector_css", "")
        resultats.append(source)
    return resultats


def _normaliser_document(
    document: Mapping[str, Any],
    source: Mapping[str, Any],
    index: int,
) -> dict[str, Any]:
    """Valide un document adapté et complète son hash de contenu."""
    contenu_valeur = document.get(
        "contenu_texte",
        document.get("contenu", document.get("texte", document.get("text", ""))),
    )
    if not isinstance(contenu_valeur, str) or not contenu_valeur.strip():
        raise ValueError("Le document source doit contenir un texte non vide.")
    contenu = contenu_valeur
    empreinte = _empreinte(contenu)
    empreinte_fournie = document.get("hash_sha256")
    if empreinte_fournie and str(empreinte_fournie).lower() != empreinte:
        raise ValueError("Le hash_sha256 fourni ne correspond pas au texte.")
    source_nom = str(document.get("source") or source.get("nom") or source["id"])
    url = str(document.get("url") or source.get("url") or "").strip()
    metadata_valeur = document.get("metadata") or {}
    if not isinstance(metadata_valeur, Mapping):
        raise TypeError("metadata doit être un objet JSON.")
    if not url and source["type"] == "pdf":
        nom_fichier = Path(str(source.get("path") or "document")).name
        url = (
            f"https://example.invalid/pdf/{source['id']}/"
            f"{nom_fichier}?extrait={index}"
        )
        metadata_valeur = {
            **dict(metadata_valeur),
            "url_placeholder": True,
        }
    if not url or not _url_http_valide(url):
        raise ValueError("Le document doit fournir une URL HTTP(S) traçable.")
    statut = document.get(
        "statut_reglementaire",
        source.get("statut_reglementaire"),
    )
    statuts_valides = {
        "EN_VIGUEUR",
        "ADOPTE_A_VENIR",
        "PROJET_PROSPECTIF",
    }
    if statut is not None and statut not in statuts_valides:
        raise ValueError("statut_reglementaire ne respecte pas le contrat.")
    date_publication = document.get("date_publication")
    return {
        "source": source_nom,
        "url": url,
        "date_publication": (
            str(date_publication) if date_publication is not None else None
        ),
        "titre": str(document.get("titre") or ""),
        "contenu_texte": contenu,
        "hash_sha256": empreinte,
        "statut_reglementaire": statut,
        "metadata": dict(metadata_valeur),
    }


def _nom_snapshot(source_id: str) -> str:
    """Produit un préfixe de fichier Windows-compatible sans chemin injecté."""
    nom = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_id).strip("._")[:80]
    if not nom:
        raise ValueError("L’identifiant source ne produit aucun nom de fichier valide.")
    suffixe = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:12]
    return f"{nom}_{suffixe}"


def _ecrire_snapshot(
    snapshots_dir: Path,
    source: Mapping[str, Any],
    outcome: AdapterOutcome,
    documents: Sequence[Mapping[str, Any]],
) -> Path:
    """Enregistre un snapshot JSON horodaté, rejouable par son identifiant."""
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    horodatage = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = snapshots_dir / (
        f"{_nom_snapshot(str(source['id']))}_{horodatage}.json"
    )
    contenu = {
        "source_id": source["id"],
        "type_source": source["type"],
        "snapshot_at": datetime.now(timezone.utc).isoformat(),
        "status": outcome.status,
        "etag": outcome.etag,
        "last_modified": outcome.last_modified,
        "documents": list(documents),
    }
    destination.write_text(
        json.dumps(contenu, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def _message_erreur_sans_secret(erreur: Exception) -> str:
    """Masque les valeurs de secrets connues avant de rapporter une panne."""
    message = f"{type(erreur).__name__}: {erreur}"
    secrets = {
        os.getenv("PISTE_CLIENT_SECRET", ""),
        os.getenv("LEGIFRANCE_CLIENT_SECRET", ""),
        os.getenv("PISTE_CLIENT_ID", ""),
        os.getenv("LEGIFRANCE_CLIENT_ID", ""),
    }
    for secret in secrets - {""}:
        message = message.replace(secret, "[masqué]")
    message = re.sub(
        r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+",
        r"\1[masqué]",
        message,
    )
    message = re.sub(
        r"(?i)(access_token|client_secret|api_key|token)([\"'=:\s]+)[^&\s,\"'}]+",
        r"\1\2[masqué]",
        message,
    )
    message = re.sub(
        r"(https?://[^?\s]+)\?[^\s)\"']+",
        r"\1?[paramètres masqués]",
        message,
    )
    return message


def run_configured_ingestion(
    config_path: str | Path,
    db_path: str | Path,
    force: bool = False,
    source_ids: Sequence[str] | None = None,
    snapshots_dir: str | Path | None = Path("data/raw/snapshots"),
    dry_run: bool = False,
    *,
    due_only: bool = False,
    include_pdf: bool = False,
) -> dict[str, Any]:
    """Exécute le registre source par source sans propager une panne isolée."""
    from src.ingestion.db import init_db
    from src.ingestion.scheduler import (
        compute_next_check_at,
        get_source_sync_state,
        is_source_due,
        record_sync_result,
    )

    sources = _charger_configuration(config_path)
    selection = set(source_ids) if source_ids is not None else None
    identifiants = {str(source["id"]) for source in sources}
    inconnus = selection - identifiants if selection is not None else set()
    if inconnus:
        raise ValueError(f"Sources absentes du registre : {sorted(inconnus)}.")
    if not dry_run:
        init_db(db_path)
    repertoire_snapshots = Path(snapshots_dir) if snapshots_dir is not None else None
    maintenant = datetime.now(timezone.utc)
    resultats: list[dict[str, Any]] = []

    for source in sources:
        source_id = str(source["id"])
        type_source = str(source["type"])
        frequence = str(source["frequence"])
        etat = (
            get_source_sync_state(db_path, source_id)
            if not dry_run
            else None
        )
        raison_skip: str | None = None
        enregistrer_skip = True
        if selection is not None and source_id not in selection:
            raison_skip = "source non demandée"
            enregistrer_skip = False
        elif not source["enabled"]:
            raison_skip = "source désactivée dans le registre"
        elif type_source == "pdf" and not include_pdf:
            raison_skip = "traitement PDF non activé (ajouter --pdf)"
            enregistrer_skip = False
        elif (
            type_source in {"web", "rss", "api"}
            and not source["cgu_verifiees"]
        ):
            raison_skip = "CGU non vérifiées ; aucune requête réseau effectuée"
        elif due_only and not is_source_due(
            etat,
            frequence,
            maintenant,
            force=force,
        ):
            raison_skip = "source non échue selon sa fréquence"
            enregistrer_skip = False

        if dry_run:
            raison = raison_skip or "simulation : aucune requête ni écriture"
            resultats.append(
                {
                    "source_id": source_id,
                    "type_source": type_source,
                    "status": "SKIPPED",
                    "message": raison,
                    "documents": 0,
                    "snapshot": None,
                    "next_check_at": compute_next_check_at(
                        etat,
                        frequence,
                        maintenant,
                    ).isoformat(),
                }
            )
            continue

        if raison_skip is not None:
            etat_enregistre = (
                record_sync_result(
                    db_path,
                    source_id,
                    type_source,
                    frequence,
                    "SKIPPED",
                    now=maintenant,
                    error=None,
                )
                if enregistrer_skip
                else etat
            )
            resultats.append(
                {
                    "source_id": source_id,
                    "type_source": type_source,
                    "status": "SKIPPED",
                    "message": raison_skip,
                    "documents": 0,
                    "snapshot": None,
                    "next_check_at": compute_next_check_at(
                        etat_enregistre,
                        frequence,
                        maintenant,
                    ).isoformat(),
                }
            )
            continue

        try:
            adaptateur = ADAPTER_REGISTRY[type_source]
            outcome = adaptateur.fetch(
                source,
                etat,
                snapshots_dir=repertoire_snapshots,
            )
            if outcome.status not in SYNC_STATUSES:
                raise ValueError(
                    f"Statut invalide retourné par l’adaptateur : {outcome.status!r}."
                )
            documents = (
                [
                    _normaliser_document(document, source, index)
                    for index, document in enumerate(outcome.documents)
                ]
                if outcome.status == "OK"
                else []
            )
            urls = [str(document["url"]) for document in documents]
            if len(urls) != len(set(urls)):
                raise ValueError(
                    "Plusieurs documents partagent la même URL ; "
                    "fournir une URL unique par document."
                )
            snapshot: Path | None = None
            if (
                outcome.status == "OK"
                and repertoire_snapshots is not None
                and type_source != "replay"
            ):
                snapshot = _ecrire_snapshot(
                    repertoire_snapshots,
                    source,
                    outcome,
                    documents,
                )
            ingestions: list[IngestionResult] = []
            if outcome.status == "OK":
                for document in documents:
                    publication = Publication(
                        source=str(document["source"]),
                        url=str(document["url"]),
                        titre=str(document["titre"]),
                        date_publication=document["date_publication"],
                        contenu=str(document["contenu_texte"]),
                        format_source=f"adaptateur:{type_source}",
                    )
                    ingestions.append(ingest_document(publication, db_path))
            empreinte_globale = (
                _empreinte(
                    "\n".join(
                        str(document["hash_sha256"])
                        for document in documents
                    )
                )
                if documents
                else None
            )
            etat_enregistre = record_sync_result(
                db_path,
                source_id,
                type_source,
                frequence,
                outcome.status,
                now=maintenant,
                etag=outcome.etag,
                last_modified=outcome.last_modified,
                last_content_hash=empreinte_globale,
                error=(
                    outcome.error
                    or outcome.health_warning
                    or (
                        "L’adaptateur a signalé une erreur."
                        if outcome.status == "ERROR"
                        else None
                    )
                ),
            )
            resultats.append(
                {
                    "source_id": source_id,
                    "type_source": type_source,
                    "status": outcome.status,
                    "message": (
                        outcome.error
                        or outcome.health_warning
                        or (
                            "L’adaptateur a signalé une erreur."
                            if outcome.status == "ERROR"
                            else None
                        )
                    ),
                    "http_status": outcome.http_status,
                    "documents": len(documents),
                    "ingestions": [resultat.statut for resultat in ingestions],
                    "snapshot": str(snapshot) if snapshot else None,
                    "next_check_at": compute_next_check_at(
                        etat_enregistre,
                        frequence,
                        maintenant,
                    ).isoformat(),
                }
            )
        except Exception as erreur:
            message = _message_erreur_sans_secret(erreur)
            LOGGER.error(
                "Échec isolé de la source %s (%s) : %s",
                source_id,
                type_source,
                message,
            )
            etat_enregistre = record_sync_result(
                db_path,
                source_id,
                type_source,
                frequence,
                "ERROR",
                now=maintenant,
                error=message,
            )
            resultats.append(
                {
                    "source_id": source_id,
                    "type_source": type_source,
                    "status": "ERROR",
                    "message": message,
                    "documents": 0,
                    "snapshot": None,
                    "next_check_at": compute_next_check_at(
                        etat_enregistre,
                        frequence,
                        maintenant,
                    ).isoformat(),
                }
            )

    comptes = {
        status: sum(resultat["status"] == status for resultat in resultats)
        for status in sorted(SYNC_STATUSES)
    }
    return {
        "dry_run": dry_run,
        "sources_total": len(resultats),
        "comptes": comptes,
        "resultats": resultats,
    }


def main() -> None:
    """Expose l’ingestion configurée en CLI locale."""
    parseur = argparse.ArgumentParser(
        description="Orchestre la collecte hybride depuis un registre JSON."
    )
    parseur.add_argument("--config", default="config/sources.json")
    parseur.add_argument(
        "--mode",
        choices=("replay", "live"),
        help="Compatibilité avec l’ancienne CLI replay/live.",
    )
    parseur.add_argument("--input", help="Corpus JSON de l’ancienne CLI replay.")
    parseur.add_argument(
        "--due-only",
        action="store_true",
        help="Ne traite que les sources arrivées à échéance.",
    )
    parseur.add_argument("--force", action="store_true")
    parseur.add_argument(
        "--source-id",
        action="append",
        dest="source_ids",
        help="Filtre une source (option répétable).",
    )
    parseur.add_argument(
        "--pdf",
        action="store_true",
        help="Autorise le traitement des sources PDF activées.",
    )
    parseur.add_argument(
        "--snapshots-dir",
        default="data/raw/snapshots",
    )
    parseur.add_argument("--db-path", default=DB_PATH)
    parseur.add_argument("--dry-run", action="store_true")
    arguments = parseur.parse_args()
    if arguments.mode is not None or arguments.input is not None:
        from src.ingestion.db import init_db

        init_db(arguments.db_path)
        if arguments.mode == "live":
            collect_live(arguments.db_path)
            return
        if not arguments.input:
            parseur.error("--input est obligatoire pour l’ancien mode replay.")
        resultats_legacy = ingest_from_json(arguments.input, arguments.db_path)
        LOGGER.info("%d opérations de replay traitées.", len(resultats_legacy))
        return
    rapport = run_configured_ingestion(
        arguments.config,
        arguments.db_path,
        force=arguments.force,
        source_ids=arguments.source_ids,
        snapshots_dir=arguments.snapshots_dir,
        dry_run=arguments.dry_run,
        due_only=arguments.due_only,
        include_pdf=arguments.pdf,
    )
    print(json.dumps(rapport, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
