"""Feedback humain append-only et sélection de cas à réannoter."""

from __future__ import annotations

import csv
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from src.ingestion.db import DB_PATH, get_connection

_DECISIONS = {"Pertinent", "Faux positif"}
_SEUIL_CONFIANCE_BASSE = 0.65
_COLONNES_ANNOTATION = (
    "diff_id",
    "source",
    "date_publication",
    "texte_avant",
    "texte_apres",
    "criticite",
    "consultants_cibles",
    "commentaire",
    "annotateur",
)


def record_human_feedback(
    db_path: str | Path,
    alerte_id: int,
    consultant_id: int,
    decision: str,
    commentaire: str = "",
) -> int:
    """Ajoute un feedback et met à jour l’état courant de l’alerte."""
    if decision not in _DECISIONS:
        raise ValueError("decision doit être « Pertinent » ou « Faux positif ».")
    connexion = get_connection(db_path or DB_PATH)
    try:
        with connexion:
            curseur = connexion.execute(
                """
                INSERT INTO feedbacks (
                    alerte_id, consultant_id, decision,
                    commentaire_anonymise, date_feedback, version_modele
                ) VALUES (?, ?, ?, ?, ?, NULL)
                """,
                (
                    alerte_id,
                    consultant_id,
                    decision,
                    commentaire.strip() or None,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            statut = "PERTINENT" if decision == "Pertinent" else "FAUX_POSITIF"
            mise_a_jour = connexion.execute(
                """
                UPDATE alertes
                SET statut = ?, date_decision = ?
                WHERE id = ? AND consultant_id = ?
                """,
                (
                    statut,
                    datetime.now(timezone.utc).isoformat(),
                    alerte_id,
                    consultant_id,
                ),
            )
            if mise_a_jour.rowcount != 1:
                raise sqlite3.IntegrityError(
                    "L’alerte et le profil ne correspondent pas."
                )
            return int(curseur.lastrowid)
    finally:
        connexion.close()


def _probabilites(prediction: dict[str, Any]) -> list[float]:
    """Valide et normalise les probabilités d’une prédiction."""
    valeurs = prediction.get(
        "probabilites_par_classe",
        prediction.get("probabilities"),
    )
    if not isinstance(valeurs, dict) or not valeurs:
        raise ValueError(
            "Chaque prédiction doit contenir probabilites_par_classe."
        )
    probabilites = [float(valeur) for valeur in valeurs.values()]
    if any(
        not math.isfinite(valeur) or not 0.0 <= valeur <= 1.0
        for valeur in probabilites
    ):
        raise ValueError("Les probabilités doivent être finies et entre 0 et 1.")
    somme = sum(probabilites)
    if somme <= 0:
        raise ValueError("La somme des probabilités doit être positive.")
    return [valeur / somme for valeur in probabilites]


def select_uncertain_samples(
    predictions: Sequence[dict[str, Any]],
    top_k: int = 10,
    strategy: Literal["margin", "entropy"] = "margin",
) -> list[dict[str, Any]]:
    """Classe les prédictions par faible marge ou forte entropie."""
    if top_k < 0:
        raise ValueError("top_k ne peut pas être négatif.")
    if strategy not in {"margin", "entropy"}:
        raise ValueError("strategy doit être « margin » ou « entropy ».")
    classements: list[tuple[int, float, dict[str, Any]]] = []
    for index, prediction in enumerate(predictions):
        probabilites = sorted(_probabilites(prediction), reverse=True)
        if strategy == "margin":
            mesure = (
                probabilites[0] - probabilites[1]
                if len(probabilites) > 1
                else probabilites[0]
            )
            score_incertitude = 1.0 - mesure
        else:
            mesure = -sum(
                proba * math.log(proba)
                for proba in probabilites
                if proba > 0
            )
            score_incertitude = mesure
        element = {
            **prediction,
            "strategie_incertitude": strategy,
            "score_incertitude": float(score_incertitude),
            "marge_top_1_top_2": float(
                probabilites[0] - probabilites[1]
                if len(probabilites) > 1
                else probabilites[0]
            ),
        }
        cle_tri = mesure if strategy == "margin" else -score_incertitude
        classements.append((index, cle_tri, element))
    classements.sort(key=lambda resultat: (resultat[1], resultat[0]))
    return [element for _, _, element in classements[:top_k]]


def export_reannotation_batch(
    db_path: str | Path,
    output_csv: str | Path,
    top_k: int = 20,
    annotateur: str = "",
) -> dict[str, Any]:
    """Exporte les cas prioritaires et préremplit l’annotateur si fourni.

    Sans annotateur, la colonne reste vide et le lot CSV doit être assigné
    avant le début de la réannotation.
    """
    if top_k < 0:
        raise ValueError("top_k ne peut pas être négatif.")
    connexion = get_connection(db_path or DB_PATH)
    try:
        connexion.row_factory = sqlite3.Row
        lignes = connexion.execute(
            """
            SELECT
                a.id AS alerte_id,
                a.changement_id AS diff_id,
                a.consultant_id,
                a.classe_criticite,
                a.score_criticite,
                c.code_profil,
                f.id AS feedback_id,
                f.decision,
                ch.texte_avant,
                ch.texte_apres,
                d.source,
                d.date_publication
            FROM alertes AS a
            JOIN changements AS ch ON ch.id = a.changement_id
            JOIN documents AS d ON d.id = ch.document_id
            JOIN consultants AS c ON c.id = a.consultant_id
            LEFT JOIN feedbacks AS f
              ON f.alerte_id = a.id AND f.consultant_id = a.consultant_id
            ORDER BY a.changement_id, a.id, f.date_feedback DESC, f.id DESC
            """
        ).fetchall()
    finally:
        connexion.close()

    par_changement: dict[int, dict[str, Any]] = {}
    derniers_feedbacks: dict[int, tuple[int, str]] = {}
    for ligne in lignes:
        alerte_id = int(ligne["alerte_id"])
        if ligne["feedback_id"] is not None and alerte_id not in derniers_feedbacks:
            derniers_feedbacks[alerte_id] = (
                int(ligne["feedback_id"]),
                str(ligne["decision"]),
            )
        changement_id = int(ligne["diff_id"])
        element = par_changement.setdefault(
            changement_id,
            {
                "diff_id": changement_id,
                "source": str(ligne["source"] or ""),
                "date_publication": str(ligne["date_publication"] or ""),
                "texte_avant": str(ligne["texte_avant"] or ""),
                "texte_apres": str(ligne["texte_apres"] or ""),
                "criticite": str(ligne["classe_criticite"]),
                "consultants_cibles": set(),
                "alertes": set(),
                "scores": [],
            },
        )
        element["consultants_cibles"].add(str(ligne["code_profil"]))
        element["alertes"].add(alerte_id)
        if ligne["score_criticite"] is not None:
            element["scores"].append(float(ligne["score_criticite"]))

    priorites: list[tuple[tuple[int, int, float, int], dict[str, Any]]] = []
    compteurs = {"faux_positifs": 0, "desaccords": 0, "incertains": 0}
    for changement_id, element in par_changement.items():
        decisions = [
            derniers_feedbacks[alerte_id][1]
            for alerte_id in element["alertes"]
            if alerte_id in derniers_feedbacks
        ]
        faux_positif = "Faux positif" in decisions
        desaccord = len(set(decisions)) > 1
        confiance = min(element["scores"]) if element["scores"] else None
        incertain = confiance is None or confiance <= _SEUIL_CONFIANCE_BASSE
        if not (faux_positif or desaccord or incertain):
            continue
        motifs: list[str] = []
        if faux_positif:
            motifs.append("faux positif")
        if desaccord:
            motifs.append("désaccord humain")
        if incertain:
            motifs.append("confiance faible ou indisponible")
        element_export = {
            **element,
            "consultants_cibles": ";".join(sorted(element["consultants_cibles"])),
            "commentaire": "Réannotation prioritaire : " + ", ".join(motifs) + ".",
            "annotateur": annotateur.strip(),
            "_faux_positif": faux_positif,
            "_desaccord": desaccord,
            "_incertain": incertain,
        }
        priorites.append(
            (
                (
                    0 if desaccord else 1,
                    0 if faux_positif else 1,
                    confiance if confiance is not None else -1.0,
                    changement_id,
                ),
                element_export,
            )
        )

    priorites.sort(key=lambda element: element[0])
    selection = [element for _, element in priorites[:top_k]]
    for element in selection:
        compteurs["faux_positifs"] += int(element["_faux_positif"])
        compteurs["desaccords"] += int(element["_desaccord"])
        compteurs["incertains"] += int(element["_incertain"])
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as fichier:
        redacteur = csv.DictWriter(
            fichier,
            fieldnames=_COLONNES_ANNOTATION,
            extrasaction="ignore",
        )
        redacteur.writeheader()
        redacteur.writerows(selection)
    return {
        "output_csv": str(destination),
        "nombre_lignes": len(selection),
        **compteurs,
    }


def get_feedback_statistics(db_path: str | Path) -> dict[str, int]:
    """Retourne les compteurs des deux décisions humaines autorisées."""
    statistiques = {decision: 0 for decision in sorted(_DECISIONS)}
    connexion = get_connection(db_path or DB_PATH)
    try:
        lignes = connexion.execute(
            "SELECT decision, COUNT(*) FROM feedbacks GROUP BY decision"
        ).fetchall()
    finally:
        connexion.close()
    for decision, nombre in lignes:
        if decision in statistiques:
            statistiques[str(decision)] = int(nombre)
    return statistiques
