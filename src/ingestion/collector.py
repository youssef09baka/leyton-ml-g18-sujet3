"""Collecte prudente et persistance des publications de veille."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence
from urllib.parse import urljoin, urlparse

import requests
from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
USER_AGENT = "G18-CIR-CII-Veille/1.0 (collecte respectueuse des CGU)"
DB_PATH = os.getenv("DB_PATH") or "data/veille.db"
LEGIFRANCE_CLIENT_ID = os.getenv("LEGIFRANCE_CLIENT_ID", "")
LEGIFRANCE_CLIENT_SECRET = os.getenv("LEGIFRANCE_CLIENT_SECRET", "")
LEGIFRANCE_ENV = os.getenv("LEGIFRANCE_ENV", "sandbox")
LEGIFRANCE_API_BASE_URL = os.getenv("LEGIFRANCE_API_BASE_URL", "")
LEGIFRANCE_OAUTH_URL = os.getenv("LEGIFRANCE_OAUTH_URL", "")
BOFIP_RSS_URL = os.getenv("BOFIP_RSS_URL", "")
COLLECTION_DELAY_SECONDS = float(os.getenv("COLLECTION_DELAY_SECONDS", "2.0"))
TIMEOUT_SECONDS = 15.0
RETRY_LIMIT = 2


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
    return analysee.scheme.lower() in {"http", "https"} and bool(analysee.netloc)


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

    @property
    def is_configured(self) -> bool:
        """Indique si les identifiants et les deux endpoints sont fournis."""
        return all(
            (
                self.client_id,
                self.client_secret,
                self.api_base_url,
                self.oauth_url,
            )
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
    ) -> Any | None:
        """Appelle un endpoint explicitement fourni par l’intégrateur."""
        if not self.is_configured:
            LOGGER.warning(
                "Appel Légifrance ignoré : identifiants et endpoints à configurer."
            )
            return None
        if not endpoint.strip():
            raise ValueError("L’endpoint API doit être fourni explicitement.")
        jeton = self._access_token or self.authenticate()
        if jeton is None:
            return None
        url = urljoin(self.api_base_url.rstrip("/") + "/", endpoint.lstrip("/"))
        reponse = _requete_avec_reprises(
            lambda: requests.get(
                url,
                params=params,
                headers={
                    "Authorization": f"Bearer {jeton}",
                    "User-Agent": USER_AGENT,
                },
                timeout=self.timeout,
            ),
            delay_seconds=self.delay_seconds,
        )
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


def main() -> None:
    """Expose le mode replay hors ligne ou la collecte live configurée."""
    parseur = argparse.ArgumentParser(
        description="Collecte prudente des publications CIR/CII."
    )
    parseur.add_argument("--mode", choices=("replay", "live"), default="replay")
    parseur.add_argument("--input", help="Corpus JSON local en mode replay.")
    parseur.add_argument("--db-path", default=DB_PATH)
    arguments = parseur.parse_args()

    if arguments.mode == "replay" and not arguments.input:
        parseur.error("--input est obligatoire en mode replay.")
    from src.ingestion.db import init_db

    init_db(arguments.db_path)
    if arguments.mode == "replay":
        resultats = ingest_from_json(arguments.input, arguments.db_path)
        LOGGER.info("%d opérations de replay traitées.", len(resultats))
    else:
        collect_live(arguments.db_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
