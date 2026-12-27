"""Orchestration locale du pipeline de veille sur un corpus JSON."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from src.diff.diff_engine import compute_diff, detect_and_store_diffs
from src.ingestion.collector import ingest_from_json
from src.ingestion.db import DB_PATH, get_connection, init_db, seed_consultants
from src.ml.baseline_criticite import predict_criticite
from src.ml.entities import extract_entities_change
from src.ml.router import route_alert

LOGGER = logging.getLogger(__name__)


def _charger_corpus(chemin: str | Path) -> list[dict[str, Any]]:
    """Charge les exemples utilisés pour l’ingestion et les labels fictifs."""
    with Path(chemin).open("r", encoding="utf-8") as fichier:
        donnees: Any = json.load(fichier)
    exemples = (
        donnees.get("exemples", donnees.get("changements"))
        if isinstance(donnees, dict)
        else donnees
    )
    if not isinstance(exemples, list):
        raise ValueError("Le corpus doit contenir une liste d’exemples.")
    return exemples


def _predire(
    changement: dict[str, Any],
    model_path: str | Path | None,
    labels_fictifs: dict[tuple[str, str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Utilise le modèle fourni ou un label du corpus fictif explicitement."""
    if model_path is not None:
        return predict_criticite(model_path, [changement])[0]
    cle = (
        changement["source"],
        changement["url"],
        changement["texte_avant"],
        changement["texte_apres"],
    )
    exemple = labels_fictifs.get(cle)
    if exemple is None or "criticite" not in exemple:
        raise ValueError(
            "Un modèle entraîné est requis pour tout changement sans label fictif."
        )
    score = float(exemple.get("score_criticite", 1.0))
    return {
        "criticite": str(exemple["criticite"]),
        "score_confiance": score,
        "probabilites_par_classe": {
            str(exemple["criticite"]): score,
        },
    }


def run_pipeline(
    corpus_path: str | Path,
    db_path: str | Path = DB_PATH,
    *,
    consultants_path: str | Path | None = None,
    model_path: str | Path | None = None,
    method: str = "tfidf",
    threshold: float = 0.1,
) -> dict[str, Any]:
    """Exécute ingestion → diff → criticité → routage → persistance."""
    if method not in {"tfidf", "embedding"}:
        raise ValueError("method doit être « tfidf » ou « embedding ».")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold doit être compris entre 0 et 1.")
    chemin_corpus = Path(corpus_path)
    chemin_consultants = (
        Path(consultants_path)
        if consultants_path is not None
        else Path(__file__).resolve().parents[1] / "data" / "consultants.json"
    )
    exemples = _charger_corpus(chemin_corpus)
    labels_fictifs: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for exemple in exemples:
        if not isinstance(exemple, dict):
            raise ValueError("Chaque exemple du corpus doit être un objet.")
        champs = ("source", "url", "texte_avant", "texte_apres")
        if all(isinstance(exemple.get(champ), str) for champ in champs):
            cle = tuple(str(exemple[champ]) for champ in champs)
            labels_fictifs[cle] = exemple

    init_db(db_path)
    seed_consultants(chemin_consultants, db_path)
    resultats_ingestion = ingest_from_json(chemin_corpus, db_path)
    nouveaux_diffs = detect_and_store_diffs(db_path)

    connexion = get_connection(db_path)
    try:
        connexion.row_factory = sqlite3.Row
        lignes = connexion.execute(
            """
            SELECT
                ch.id AS changement_id,
                ch.document_id,
                ch.texte_avant,
                ch.texte_apres,
                d.source,
                d.url,
                d.titre,
                d.date_publication
            FROM changements AS ch
            JOIN documents AS d ON d.id = ch.document_id
            ORDER BY ch.id
            """
        ).fetchall()
    finally:
        connexion.close()

    alertes_persistées = 0
    traitements: list[dict[str, Any]] = []
    connexions_ecriture = get_connection(db_path)
    try:
        with connexions_ecriture:
            for ligne in lignes:
                changement = {
                    "changement_id": int(ligne["changement_id"]),
                    "document_id": int(ligne["document_id"]),
                    "source": str(ligne["source"]),
                    "url": str(ligne["url"]),
                    "titre": str(ligne["titre"] or ""),
                    "date_publication": str(ligne["date_publication"] or ""),
                    "texte_avant": str(ligne["texte_avant"] or ""),
                    "texte_apres": str(ligne["texte_apres"] or ""),
                }
                resultat_diff = compute_diff(
                    changement["texte_avant"],
                    changement["texte_apres"],
                )
                entites = extract_entities_change(
                    changement["texte_avant"],
                    changement["texte_apres"],
                )
                texte_cite = str(resultat_diff["texte_cite"])
                if (
                    not changement["source"]
                    or not changement["url"]
                    or not changement["date_publication"]
                    or not texte_cite
                ):
                    raise ValueError(
                        "Un changement sans provenance complète ne peut pas "
                        "produire d’alerte."
                    )
                prediction = _predire(
                    changement,
                    model_path,
                    labels_fictifs,
                )
                alerte = {
                    **changement,
                    "criticite": prediction["criticite"],
                    "texte_cite": texte_cite,
                }
                routage = route_alert(
                    alerte,
                    chemin_consultants,
                    method=method,
                    threshold=threshold,
                )
                profils = routage["consultants_cibles"]
                if prediction["criticite"] == "Bruit" and profils:
                    raise RuntimeError("Le routeur a ciblé une alerte Bruit.")
                explanation = json.dumps(
                    {
                        "motif": routage["motif"],
                        "methode_routage": routage["methode_routage"],
                        "scores_par_profil": routage["scores_par_profil"],
                        "termes_declencheurs": routage["termes_declencheurs"],
                        "entites_extraites": entites,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                for profil in profils:
                    consultant = connexions_ecriture.execute(
                        "SELECT id FROM consultants WHERE code_profil = ?",
                        (profil,),
                    ).fetchone()
                    if consultant is None:
                        raise ValueError(f"Profil non chargé : {profil}.")
                    score_routage = float(routage["scores_par_profil"][profil])
                    curseur = connexions_ecriture.execute(
                        """
                        INSERT OR IGNORE INTO alertes (
                            changement_id, consultant_id, classe_criticite,
                            score_criticite, score_routage, texte_cite,
                            explication, date_creation
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                        """,
                        (
                            changement["changement_id"],
                            int(consultant[0]),
                            prediction["criticite"],
                            float(prediction["score_confiance"]),
                            score_routage,
                            texte_cite,
                            explanation,
                        ),
                    )
                    if curseur.rowcount:
                        alertes_persistées += 1
                    else:
                        connexions_ecriture.execute(
                            """
                            UPDATE alertes SET
                            classe_criticite = ?,
                            score_criticite = ?,
                            score_routage = ?,
                            texte_cite = ?,
                            explication = ?
                            WHERE changement_id = ? AND consultant_id = ?
                            """,
                            (
                                prediction["criticite"],
                                float(prediction["score_confiance"]),
                                score_routage,
                                texte_cite,
                                explanation,
                                changement["changement_id"],
                                int(consultant[0]),
                            ),
                        )
                traitements.append(
                    {
                        "changement_id": changement["changement_id"],
                        "criticite": prediction["criticite"],
                        "score_confiance": float(prediction["score_confiance"]),
                        "consultants_cibles": profils,
                        "texte_cite": texte_cite,
                    }
                )
    finally:
        connexions_ecriture.close()

    return {
        "documents_rejoues": len(resultats_ingestion),
        "changements_detectes": len(nouveaux_diffs),
        "alertes_inserees": alertes_persistées,
        "alertes_traitees": len(traitements),
        "traitements": traitements,
        "db_path": str(db_path),
    }


def _dates_synthese(
    db_path: str | Path,
    date_debut: str | None,
    date_fin: str | None,
) -> tuple[str, str]:
    """Résout les bornes absentes depuis les dates des documents en base."""
    connexion = get_connection(db_path)
    try:
        dates = connexion.execute(
            """
            SELECT MIN(substr(date_publication, 1, 10)),
                   MAX(substr(date_publication, 1, 10))
            FROM documents
            WHERE date_publication IS NOT NULL AND date_publication != ''
            """
        ).fetchone()
    finally:
        connexion.close()
    date_min, date_max = dates
    debut = date_debut or date_min
    fin = date_fin or date_max
    if not debut or not fin:
        raise ValueError(
            "Impossible de déduire la période : aucune date de publication "
            "n’est présente en base."
        )
    return str(debut), str(fin)


def main() -> None:
    """Rejoue localement un corpus ; la collecte en ligne est séparée."""
    parseur = argparse.ArgumentParser(
        description=(
            "Orchestrateur local en rejeu : ingestion du corpus, diff, "
            "classification, routage et synthèse optionnelle."
        )
    )
    parseur.add_argument(
        "--corpus",
        default=str(
            Path(__file__).resolve().parents[1]
            / "data"
            / "raw"
            / "sample_corpus_fictif.json"
        ),
    )
    parseur.add_argument("--db-path", default=DB_PATH)
    parseur.add_argument("--model-path")
    parseur.add_argument("--method", choices=("tfidf", "embedding"), default="tfidf")
    parseur.add_argument("--threshold", type=float, default=0.1)
    parseur.add_argument(
        "--generate-synthesis",
        action="store_true",
        help="Génère un brouillon sourcé après le rejeu local.",
    )
    parseur.add_argument(
        "--date-debut",
        help="Borne inclusive ISO AAAA-MM-JJ (défaut : date minimale en base).",
    )
    parseur.add_argument(
        "--date-fin",
        help="Borne inclusive ISO AAAA-MM-JJ (défaut : date maximale en base).",
    )
    parseur.add_argument("--reports-dir", default="reports")
    arguments = parseur.parse_args()
    resultat = run_pipeline(
        arguments.corpus,
        arguments.db_path,
        model_path=arguments.model_path,
        method=arguments.method,
        threshold=arguments.threshold,
    )
    LOGGER.info(
        "Pipeline terminé : %s changements, %s alertes.",
        resultat["changements_detectes"],
        resultat["alertes_inserees"],
    )
    if arguments.generate_synthesis:
        from src.synthesis.generator import generate_synthesis

        date_debut, date_fin = _dates_synthese(
            arguments.db_path,
            arguments.date_debut,
            arguments.date_fin,
        )
        synthese = generate_synthesis(
            date_debut,
            date_fin,
            arguments.db_path,
            arguments.reports_dir,
        )
        LOGGER.info(
            "Synthèse %s générée pour la période inclusive %s à %s.",
            synthese["id"],
            date_debut,
            date_fin,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
