"""Extraction extractive des entités réglementaires fictives ou sourcées."""

from __future__ import annotations

import re
from typing import Any


_MOTIF_POURCENTAGE = re.compile(
    r"(?<!\w)(\d+(?:[.,]\d+)?\s*%)(?!\w)",
)
_MOTIF_MONTANT = re.compile(
    r"(?<!\w)(\d[\d\s\u00a0\u202f]*(?:[.,]\d+)?\s*(?:€|euros?))(?!\w)",
    re.IGNORECASE,
)
_MOTIF_DATE = re.compile(
    r"(?<!\w)(?:"
    r"\d{1,2}(?:er)?\s+(?:janvier|février|mars|avril|mai|juin|juillet|"
    r"août|septembre|octobre|novembre|décembre)\s+(?:19|20)\d{2}"
    r"|(?:19|20)\d{2}-\d{2}-\d{2}"
    r"|(?:19|20)\d{2}"
    r"|(?:\d{1,2}[/-]){1,2}(?:19|20)\d{2}"
    r")(?!\w)",
    re.IGNORECASE,
)
_MOTIF_ARTICLE = re.compile(
    r"(?<!\w)(article\s+\d+(?:\s*(?:bis|ter|quater|quinquies))?"
    r"(?:\s+[A-Z])?)(?!\w)",
    re.IGNORECASE,
)
_MOTIF_CGI = re.compile(r"(?<!\w)(CGI|code général des impôts)(?!\w)", re.IGNORECASE)
_MOTIF_BOI = re.compile(r"(?<!\w)(BOI-[A-Z0-9.-]+)(?!\w)", re.IGNORECASE)


def _extraire(
    texte: str,
    motif: re.Pattern[str],
) -> list[dict[str, Any]]:
    """Retourne les correspondances uniques avec leur offset exact."""
    correspondances: dict[tuple[str, int], dict[str, Any]] = {}
    for match in motif.finditer(texte):
        valeur = match.group(0)
        cle = (valeur, match.start())
        correspondances[cle] = {
            "valeur": valeur,
            "debut": match.start(),
            "fin": match.end(),
        }
    return list(correspondances.values())


def extract_entities(text: str) -> dict[str, list[dict[str, Any]]]:
    """Extrait seulement les valeurs retrouvables dans le texte fourni."""
    if not isinstance(text, str):
        raise TypeError("text doit être une chaîne de caractères.")
    return {
        "taux": _extraire(text, _MOTIF_POURCENTAGE),
        "montants_plafonds": _extraire(text, _MOTIF_MONTANT),
        "dates": _extraire(text, _MOTIF_DATE),
        "articles_cgi": _extraire(text, _MOTIF_ARTICLE),
        "references_cgi": _extraire(text, _MOTIF_CGI),
        "references_boi": _extraire(text, _MOTIF_BOI),
    }


def extract_entities_change(
    texte_avant: str,
    texte_apres: str,
) -> dict[str, Any]:
    """Compare les entités avant/après sans inférer une portée juridique."""
    if not isinstance(texte_avant, str) or not isinstance(texte_apres, str):
        raise TypeError("Les deux textes doivent être des chaînes de caractères.")
    avant = extract_entities(texte_avant)
    apres = extract_entities(texte_apres)
    changements: dict[str, list[dict[str, Any]]] = {}
    for categorie in apres:
        valeurs_avant = {
            str(entite["valeur"]).casefold()
            for entite in avant[categorie]
        }
        changements[categorie] = [
            entite
            for entite in apres[categorie]
            if str(entite["valeur"]).casefold() not in valeurs_avant
        ]
    return {
        "avant": avant,
        "apres": apres,
        "nouveaux": changements,
        "texte_avant": texte_avant,
        "texte_apres": texte_apres,
    }
