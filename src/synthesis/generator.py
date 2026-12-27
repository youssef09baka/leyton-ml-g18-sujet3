"""Génération de synthèses extractives, vérifiables et idempotentes."""

from __future__ import annotations

import html
import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.ingestion.db import DB_PATH, get_connection

VERSION_GENERATEUR = "extractif-v1"


def _url_http_valide(url: str) -> bool:
    """Indique si une URL peut être rendue comme lien HTTP(S)."""
    try:
        analysee = urlparse(url.strip())
    except ValueError:
        return False
    return analysee.scheme.lower() in {"http", "https"} and bool(analysee.netloc)


def _valider_periode(debut: str, fin: str) -> None:
    """Vérifie le format ISO et l’ordre des bornes temporelles."""
    try:
        date_debut = date.fromisoformat(debut)
        date_fin = date.fromisoformat(fin)
    except ValueError as erreur:
        raise ValueError("Les bornes doivent être des dates ISO AAAA-MM-JJ.") from erreur
    if date_debut > date_fin:
        raise ValueError("La date de début doit précéder ou égaler la date de fin.")


def _charger_citations(
    connexion: sqlite3.Connection,
    periode_debut: str,
    periode_fin: str,
) -> list[dict[str, Any]]:
    """Charge les alertes validées et vérifie la citation contre la version."""
    connexion.row_factory = sqlite3.Row
    lignes = connexion.execute(
        """
        SELECT
            a.id AS alerte_id,
            a.changement_id,
            a.texte_cite,
            a.classe_criticite,
            c.code_profil,
            d.id AS document_id,
            d.source,
            d.url,
            d.titre,
            d.date_publication,
            ch.version_apres_id,
            ch.texte_apres,
            dv.contenu_brut AS contenu_version
        FROM alertes AS a
        JOIN changements AS ch ON ch.id = a.changement_id
        JOIN documents AS d ON d.id = ch.document_id
        JOIN document_versions AS dv ON dv.id = ch.version_apres_id
        JOIN consultants AS c ON c.id = a.consultant_id
        WHERE a.statut = 'PERTINENT'
          AND a.classe_criticite != 'Bruit'
          AND substr(d.date_publication, 1, 10) >= ?
          AND substr(d.date_publication, 1, 10) <= ?
        ORDER BY d.date_publication, d.source, d.id, a.id
        """,
        (periode_debut, periode_fin),
    ).fetchall()
    regroupements: dict[int, dict[str, Any]] = {}
    for ligne in lignes:
        citation = ligne["texte_cite"]
        contenu = ligne["contenu_version"]
        if (
            not ligne["source"]
            or not ligne["url"]
            or not ligne["date_publication"]
            or not isinstance(citation, str)
            or not citation.strip()
            or not isinstance(contenu, str)
            or citation not in contenu
            or citation not in str(ligne["texte_apres"] or "")
        ):
            raise ValueError(
                f"Provenance ou citation invalide pour l’alerte {ligne['alerte_id']}."
            )
        changement_id = int(ligne["changement_id"])
        entree = regroupements.setdefault(
            changement_id,
            {
                "changement_id": changement_id,
                "alerte_ids": [],
                "consultants_cibles": set(),
                "criticite": str(ligne["classe_criticite"]),
                "document_id": int(ligne["document_id"]),
                "version_id": int(ligne["version_apres_id"]),
                "titre": str(ligne["titre"] or ""),
                "source": str(ligne["source"]),
                "url": str(ligne["url"]),
                "date_publication": str(ligne["date_publication"]),
                "texte_cite": citation,
            },
        )
        entree["alerte_ids"].append(int(ligne["alerte_id"]))
        entree["consultants_cibles"].add(str(ligne["code_profil"]))
    resultats: list[dict[str, Any]] = []
    for entree in regroupements.values():
        entree["consultants_cibles"] = sorted(entree["consultants_cibles"])
        resultats.append(entree)
    return resultats


def _citation_markdown(texte: str) -> str:
    """Protège le texte source des interprétations HTML/Markdown."""
    echappe = html.escape(texte, quote=False)
    return "\n".join(f"> {ligne}" for ligne in echappe.splitlines())


def _rendre_markdown(
    periode_debut: str,
    periode_fin: str,
    citations: list[dict[str, Any]],
) -> str:
    """Rend un document déterministe composé uniquement de métadonnées et citations."""
    lignes = [
        "# Synthèse extractive de veille CIR/CII",
        "",
        f"**Période :** {periode_debut} au {periode_fin}",
        "**Statut :** brouillon à valider par un consultant.",
        "",
    ]
    if not citations:
        lignes.extend(
            [
                "Aucune alerte marquée « Pertinent » n’est enregistrée sur cette période.",
                "",
            ]
        )
    for citation in citations:
        titre = citation["titre"] or f"Document {citation['document_id']}"
        url = str(citation["url"])
        url_echappee = html.escape(url, quote=False)
        url_code = url_echappee.replace("`", "\\`")
        url_markdown = (
            f"<{url_echappee}>"
            if _url_http_valide(url)
            else f"`{url_code}`"
        )
        lignes.extend(
            [
                f"## {html.escape(titre, quote=False)}",
                "",
                f"**Criticité enregistrée :** {citation['criticite']}",
                f"**Passage source exact :**",
                _citation_markdown(citation["texte_cite"]),
                "",
                f"**Source :** {citation['source']}",
                f"**Date de publication :** {citation['date_publication']}",
                f"**URL :** {url_markdown}",
                f"**Profils concernés :** {', '.join(citation['consultants_cibles'])}",
                "",
            ]
        )
    return "\n".join(lignes)


def _rendre_html(
    periode_debut: str,
    periode_fin: str,
    citations: list[dict[str, Any]],
) -> str:
    """Rend une page HTML en échappant les valeurs provenant des sources."""
    elements = [
        "<!doctype html>",
        '<html lang="fr"><meta charset="utf-8">',
        "<title>Synthèse extractive CIR/CII</title><body>",
        "<h1>Synthèse extractive de veille CIR/CII</h1>",
        f"<p><strong>Période :</strong> {html.escape(periode_debut)} au "
        f"{html.escape(periode_fin)}</p>",
        "<p><strong>Statut :</strong> brouillon à valider par un consultant.</p>",
    ]
    if not citations:
        elements.append(
            "<p>Aucune alerte marquée « Pertinent » n’est enregistrée sur cette période.</p>"
        )
    for citation in citations:
        titre = citation["titre"] or f"Document {citation['document_id']}"
        url = str(citation["url"])
        url_echappee = html.escape(url, quote=True)
        lien_url = (
            f'<a href="{url_echappee}" rel="noopener noreferrer">'
            f"{html.escape(url, quote=False)}</a>"
            if _url_http_valide(url)
            else html.escape(url, quote=False)
        )
        elements.extend(
            [
                f"<article><h2>{html.escape(titre)}</h2>",
                f"<p><strong>Criticité enregistrée :</strong> "
                f"{html.escape(citation['criticite'])}</p>",
                "<p><strong>Passage source exact :</strong></p>",
                "<blockquote><pre>"
                f"{html.escape(citation['texte_cite'], quote=False)}"
                "</pre></blockquote>",
                f"<p><strong>Source :</strong> {html.escape(citation['source'])}</p>",
                f"<p><strong>Date de publication :</strong> "
                f"{html.escape(citation['date_publication'])}</p>",
                f"<p><strong>URL :</strong> {lien_url}</p>",
                f"<p><strong>Profils concernés :</strong> "
                f"{html.escape(', '.join(citation['consultants_cibles']))}</p></article>",
            ]
        )
    elements.append("</body></html>")
    return "\n".join(elements)


def _ecrire_fichiers(
    output_dir: str | Path,
    periode_debut: str,
    periode_fin: str,
    markdown: str,
    html_document: str,
) -> dict[str, str]:
    """Écrit les deux rendus dans le répertoire explicitement demandé."""
    repertoire = Path(output_dir)
    repertoire.mkdir(parents=True, exist_ok=True)
    nom = f"synthese_{periode_debut}_{periode_fin}"
    chemin_md = repertoire / f"{nom}.md"
    chemin_html = repertoire / f"{nom}.html"
    chemin_md.write_text(markdown, encoding="utf-8")
    chemin_html.write_text(html_document, encoding="utf-8")
    return {"markdown": str(chemin_md), "html": str(chemin_html)}


def generate_synthesis(
    periode_debut: str,
    periode_fin: str,
    db_path: str | Path = DB_PATH,
    output_dir: str | Path | None = None,
    version_generateur: str = VERSION_GENERATEUR,
) -> dict[str, Any]:
    """Crée un brouillon extractif en base, idempotent par période/version."""
    _valider_periode(periode_debut, periode_fin)
    if not version_generateur.strip():
        raise ValueError("version_generateur ne peut pas être vide.")
    connexion = get_connection(db_path)
    try:
        connexion.execute("BEGIN IMMEDIATE")
        existante = connexion.execute(
            """
            SELECT id, contenu, citations_json, statut_validation, date_generation
            FROM syntheses
            WHERE periode_debut = ? AND periode_fin = ?
              AND version_generateur = ?
            ORDER BY id LIMIT 1
            """,
            (periode_debut, periode_fin, version_generateur),
        ).fetchone()
        if existante is not None:
            connexion.commit()
            synthese_id, contenu, citations_json, statut, date_generation = existante
            citations = json.loads(citations_json)
        else:
            citations = _charger_citations(
                connexion,
                periode_debut,
                periode_fin,
            )
            contenu = _rendre_markdown(periode_debut, periode_fin, citations)
            date_generation = datetime.now(timezone.utc).isoformat()
            citations_json = json.dumps(
                citations,
                ensure_ascii=False,
                sort_keys=True,
            )
            curseur = connexion.execute(
                """
                INSERT INTO syntheses (
                    periode_debut, periode_fin, date_generation, contenu,
                    citations_json, statut_validation, version_generateur
                ) VALUES (?, ?, ?, ?, ?, 'BROUILLON', ?)
                """,
                (
                    periode_debut,
                    periode_fin,
                    date_generation,
                    contenu,
                    citations_json,
                    version_generateur,
                ),
            )
            synthese_id = int(curseur.lastrowid)
            statut = "BROUILLON"
            connexion.commit()
        html_document = _rendre_html(
            periode_debut,
            periode_fin,
            citations,
        )
        fichiers = (
            _ecrire_fichiers(
                output_dir,
                periode_debut,
                periode_fin,
                contenu,
                html_document,
            )
            if output_dir is not None
            else {}
        )
        return {
            "id": int(synthese_id),
            "periode_debut": periode_debut,
            "periode_fin": periode_fin,
            "date_generation": date_generation,
            "contenu": contenu,
            "citations": citations,
            "statut_validation": statut,
            "version_generateur": version_generateur,
            "fichiers": fichiers,
        }
    except Exception:
        connexion.rollback()
        raise
    finally:
        connexion.close()
