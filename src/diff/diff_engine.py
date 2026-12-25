"""Normalisation, comparaison et persistance des changements documentaires."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import logging
import os
import re
import sqlite3
import unicodedata
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
_ESPACES = re.compile(r"\s+")
_TYPOGRAPHIE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u202f": " ",
    }
)
_MOTIF_POURCENTAGE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?\s*%")
_MOTIF_MONTANT = re.compile(
    r"(?<!\w)\d[\d\s\u00a0\u202f]*(?:[.,]\d+)?\s*(?:€|euros?)(?!\w)",
    re.IGNORECASE,
)
_MOTIF_DATE = re.compile(
    r"\b(?:\d{1,2}(?:er)?[/-]\d{1,2}[/-](?:19|20)\d{2}|"
    r"(?:19|20)\d{2}-\d{2}-\d{2}|"
    r"\d{1,2}(?:er)?\s+"
    r"(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|"
    r"octobre|novembre|décembre)\s+(?:19|20)\d{2}|"
    r"(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_MOTIF_REFERENCE = re.compile(
    r"\b(?:article\s+\d+(?:\s*(?:bis|ter|quater|quinquies))?"
    r"(?:\s+[A-Z])?|CGI|BOI-[A-Z0-9.-]+)\b",
    re.IGNORECASE,
)


class _ExtracteurHTML(HTMLParser):
    """Extracteur minimal de texte qui n’exécute ni ne charge de contenu HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.fragments: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"br", "div", "p", "li", "tr", "h1", "h2", "h3"}:
            self.fragments.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"div", "p", "li", "tr", "h1", "h2", "h3"}:
            self.fragments.append(" ")

    def handle_data(self, data: str) -> None:
        self.fragments.append(data)


def _sans_html(texte: str) -> str:
    """Extrait le texte d’un fragment HTML avec la bibliothèque standard."""
    extracteur = _ExtracteurHTML()
    extracteur.feed(texte)
    extracteur.close()
    return "".join(extracteur.fragments)


def normalize_text(text: str) -> str:
    """Retire le HTML résiduel et normalise Unicode et espaces sans toucher aux chiffres."""
    texte = unicodedata.normalize("NFC", _sans_html(text))
    return _ESPACES.sub(" ", texte).strip()


def _normaliser_typographie(texte: str, ignore_case: bool) -> str:
    """Ramène les variantes purement typographiques à une forme comparable."""
    resultat = normalize_text(texte).translate(_TYPOGRAPHIE)
    return resultat.casefold() if ignore_case else resultat


def is_cosmetic_change(
    texte_avant: str,
    texte_apres: str,
    ignore_case: bool = False,
) -> bool:
    """Détecte les différences d’espacement, de balisage ou de typographie seule."""
    return _normaliser_typographie(
        texte_avant, ignore_case
    ) == _normaliser_typographie(texte_apres, ignore_case)


def _extraire_signaux(texte: str) -> dict[str, list[str]]:
    """Extrait des chaînes exactes correspondant aux signaux réglementaires."""
    motifs = {
        "pourcentages": _MOTIF_POURCENTAGE,
        "montants": _MOTIF_MONTANT,
        "dates_annees": _MOTIF_DATE,
        "references": _MOTIF_REFERENCE,
    }
    return {
        nom: list(dict.fromkeys(match.group(0) for match in motif.finditer(texte)))
        for nom, motif in motifs.items()
    }


def compute_diff(texte_avant: str, texte_apres: str) -> dict[str, Any]:
    """Calcule un diff lisible, des segments exacts et des signaux extractifs."""
    lignes_avant = texte_avant.splitlines(keepends=True)
    lignes_apres = texte_apres.splitlines(keepends=True)
    sequence = difflib.SequenceMatcher(
        None, lignes_avant, lignes_apres, autojunk=False
    )
    ajouts: list[str] = []
    suppressions: list[str] = []
    for operation, debut_avant, fin_avant, debut_apres, fin_apres in sequence.get_opcodes():
        if operation in {"delete", "replace"}:
            suppressions.extend(lignes_avant[debut_avant:fin_avant])
        if operation in {"insert", "replace"}:
            ajouts.extend(lignes_apres[debut_apres:fin_apres])

    segments_ajoutes = [segment.rstrip("\r\n") for segment in ajouts if segment.strip()]
    segments_supprimes = [
        segment.rstrip("\r\n") for segment in suppressions if segment.strip()
    ]
    candidats = segments_ajoutes or segments_supprimes
    citation = max(candidats, key=len).strip() if candidats else texte_apres
    if citation and citation not in texte_apres and texte_apres:
        citation = texte_apres

    diff_unifie = "".join(
        difflib.unified_diff(
            lignes_avant,
            lignes_apres,
            fromfile="avant",
            tofile="après",
            lineterm="",
        )
    )
    texte_signaux = "\n".join(segments_supprimes + segments_ajoutes)
    return {
        "diff_unifie": diff_unifie,
        "segments_ajoutes": segments_ajoutes,
        "segments_supprimes": segments_supprimes,
        "ratio_similarite": float(sequence.ratio()),
        "est_cosmetique": is_cosmetic_change(texte_avant, texte_apres),
        "texte_cite": citation,
        "signaux_reglementaires": _extraire_signaux(texte_signaux),
    }


def _connexion(db_path: str | Path | None) -> sqlite3.Connection:
    """Ouvre SQLite et active les clés étrangères conformément au contrat."""
    chemin = str(db_path or os.getenv("DB_PATH") or "data/veille.db")
    if chemin != ":memory:":
        Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    connexion = sqlite3.connect(chemin)
    connexion.execute("PRAGMA foreign_keys = ON")
    return connexion


def _type_changement(avant: str | None, apres: str | None) -> str:
    """Détermine la nature du changement selon les textes disponibles."""
    if not avant:
        return "ajout"
    if not apres:
        return "suppression"
    return "modification"


def detect_and_store_diffs(
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Persiste une fois chaque paire de versions consécutives non cosmétique."""
    connexion = _connexion(db_path)
    resultats: list[dict[str, Any]] = []
    try:
        documents = connexion.execute(
            """
            SELECT id, source, url, date_publication
            FROM documents ORDER BY id
            """
        ).fetchall()
        with connexion:
            for document_id, source, url, date_publication in documents:
                versions = connexion.execute(
                    """
                    SELECT id, numero_version, contenu_normalise, contenu_brut
                    FROM document_versions
                    WHERE document_id = ?
                    ORDER BY numero_version, id
                    """,
                    (document_id,),
                ).fetchall()
                if len(versions) < 2:
                    continue
                deja_enregistrees = {
                    (int(avant_id), int(apres_id))
                    for avant_id, apres_id in connexion.execute(
                        """
                        SELECT version_avant_id, version_apres_id
                        FROM changements WHERE document_id = ?
                        """,
                        (document_id,),
                    ).fetchall()
                    if avant_id is not None
                }
                for avant, apres in zip(versions, versions[1:]):
                    avant_id, _, texte_avant, brut_avant = avant
                    apres_id, _, texte_apres, brut_apres = apres
                    paire = (int(avant_id), int(apres_id))
                    if paire in deja_enregistrees:
                        continue
                    texte_avant = str(
                        brut_avant if brut_avant is not None else texte_avant or ""
                    )
                    texte_apres = str(
                        brut_apres if brut_apres is not None else texte_apres or ""
                    )
                    resultat = compute_diff(texte_avant, texte_apres)
                    if resultat["est_cosmetique"]:
                        continue
                    empreinte_diff = hashlib.sha256(
                        (
                            f"{document_id}\0{paire[0]}\0{paire[1]}\0"
                            f"{texte_avant}\0{texte_apres}"
                        ).encode("utf-8")
                    ).hexdigest()
                    curseur = connexion.execute(
                        """
                        INSERT OR IGNORE INTO changements (
                            document_id, version_avant_id, version_apres_id,
                            texte_avant, texte_apres, type_changement,
                            date_detection, empreinte_diff
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            document_id,
                            paire[0],
                            paire[1],
                            texte_avant,
                            texte_apres,
                            _type_changement(texte_avant, texte_apres),
                            datetime.now(timezone.utc).isoformat(),
                            empreinte_diff,
                        ),
                    )
                    if curseur.rowcount:
                        deja_enregistrees.add(paire)
                        resultats.append(
                            {
                                "changement_id": int(curseur.lastrowid),
                                "document_id": int(document_id),
                                "source": str(source),
                                "url": str(url),
                                "date_publication": date_publication,
                                "version_avant_id": paire[0],
                                "version_apres_id": paire[1],
                                "texte_avant": texte_avant,
                                "texte_apres": texte_apres,
                                **resultat,
                            }
                        )
        return resultats
    finally:
        connexion.close()


def main() -> None:
    """Expose la détection idempotente des changements persistés."""
    parseur = argparse.ArgumentParser(
        description="Détecte les différences entre versions SQLite."
    )
    parseur.add_argument("--db-path")
    arguments = parseur.parse_args()
    resultats = detect_and_store_diffs(arguments.db_path)
    LOGGER.info("%d changements ajoutés.", len(resultats))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
