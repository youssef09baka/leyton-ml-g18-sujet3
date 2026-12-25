"""Routage multi-label explicable vers des profils fictifs de consultants."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LOGGER = logging.getLogger(__name__)
_ORDRE_CRITICITE = {"Bruit": 0, "Important": 1, "Critique": 2}
_MODELE_EMBEDDING_PAR_DEFAUT = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def load_consultants(consultants_path: str | Path) -> list[dict[str, Any]]:
    """Charge les profils fictifs sans en coder aucun dans le module."""
    with Path(consultants_path).open("r", encoding="utf-8") as fichier:
        profils: Any = json.load(fichier)
    if not isinstance(profils, list) or not profils:
        raise ValueError("Le fichier consultants doit contenir une liste non vide.")
    ids: set[str] = set()
    for profil in profils:
        if not isinstance(profil, dict):
            raise ValueError("Chaque profil consultant doit être un objet JSON.")
        requis = {
            "consultant_id",
            "description_metier",
            "mots_cles_prioritaires",
            "sources_preferees",
            "seuil_criticite_min",
        }
        absents = requis - profil.keys()
        if absents:
            raise ValueError(f"Champs consultant absents : {sorted(absents)}")
        identifiant = str(profil["consultant_id"])
        if not identifiant or identifiant in ids:
            raise ValueError("Les identifiants consultants doivent être uniques.")
        ids.add(identifiant)
        if profil["seuil_criticite_min"] not in {"Critique", "Important"}:
            raise ValueError(
                f"Seuil de criticité invalide pour le profil {identifiant}."
            )
        if not isinstance(profil["mots_cles_prioritaires"], list):
            raise ValueError("Les mots-clés prioritaires doivent former une liste.")
        if not isinstance(profil["sources_preferees"], list):
            raise ValueError("Les sources préférées doivent former une liste.")
    return profils


def _texte_alerte(alerte: dict[str, Any]) -> str:
    """Assemble les éléments comparables sans perdre le texte d’origine."""
    morceaux = [
        str(alerte.get("source") or ""),
        str(alerte.get("texte_apres") or ""),
        str(alerte.get("diff") or ""),
    ]
    return "\n".join(morceau for morceau in morceaux if morceau)


def _texte_profil(profil: dict[str, Any]) -> str:
    """Assemble description et mots-clés déclarés dans le profil."""
    mots_cles = " ".join(str(mot) for mot in profil["mots_cles_prioritaires"])
    return f"{profil['description_metier']} {mots_cles}"


def _termes_declencheurs(
    texte: str,
    profils: Sequence[dict[str, Any]],
) -> dict[str, list[str]]:
    """Renvoie les mots-clés réellement présents dans le texte de l’alerte."""
    texte_normalise = texte.casefold()
    declencheurs: dict[str, list[str]] = {}
    for profil in profils:
        termes: list[str] = []
        for terme in profil["mots_cles_prioritaires"]:
            terme_normalise = str(terme).casefold().strip()
            motif = rf"(?<!\w){re.escape(terme_normalise)}(?!\w)"
            if terme_normalise and re.search(motif, texte_normalise):
                termes.append(str(terme))
        if termes:
            declencheurs[str(profil["consultant_id"])] = termes[:5]
    return declencheurs


def _scores_tfidf(
    texte_alerte: str,
    profils: Sequence[dict[str, Any]],
) -> list[float]:
    """Calcule la similarité cosinus TF-IDF en mémoire et hors ligne."""
    textes_profils = [_texte_profil(profil) for profil in profils]
    if not texte_alerte.strip():
        return [0.0] * len(profils)
    vecteur = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrice = vecteur.fit_transform([texte_alerte, *textes_profils])
    return [
        float(score)
        for score in cosine_similarity(matrice[0:1], matrice[1:]).ravel()
    ]


def _scores_embedding(
    texte_alerte: str,
    profils: Sequence[dict[str, Any]],
    model_name: str,
) -> list[float]:
    """Charge paresseusement un encodeur multilingue adapté au français."""
    from sentence_transformers import SentenceTransformer

    modele = SentenceTransformer(model_name)
    vecteurs = modele.encode(
        [texte_alerte, *[_texte_profil(profil) for profil in profils]],
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    reference = np.asarray(vecteurs[0], dtype=float)
    autres = np.asarray(vecteurs[1:], dtype=float)
    normes = np.linalg.norm(autres, axis=1) * np.linalg.norm(reference)
    produits = autres @ reference
    return [
        float(valeur) if norme > 0 else 0.0
        for valeur, norme in zip(produits / np.maximum(normes, 1e-12), normes)
    ]


def route_alert(
    alerte: dict[str, Any],
    consultants_path: str | Path,
    method: str = "tfidf",
    threshold: float = 0.1,
    *,
    source_bonus: float = 0.05,
    embedding_model_name: str = _MODELE_EMBEDDING_PAR_DEFAUT,
) -> dict[str, Any]:
    """Classe les profils pertinents et bloque systématiquement le bruit."""
    if method not in {"tfidf", "embedding"}:
        raise ValueError("La méthode doit être « tfidf » ou « embedding ».")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold doit être compris entre 0 et 1.")
    if not 0.0 <= source_bonus <= 1.0:
        raise ValueError("source_bonus doit être compris entre 0 et 1.")
    criticite = str(alerte.get("criticite") or "")
    if criticite not in _ORDRE_CRITICITE:
        raise ValueError(f"Classe de criticité inconnue : {criticite!r}.")
    profils = load_consultants(consultants_path)
    ids = [str(profil["consultant_id"]) for profil in profils]
    if criticite == "Bruit":
        return {
            "consultants_cibles": [],
            "scores_par_profil": {identifiant: 0.0 for identifiant in ids},
            "termes_declencheurs": {},
            "methode_routage": method,
            "motif": "Criticité Bruit : aucun profil ne doit être notifié.",
        }

    texte = _texte_alerte(alerte)
    if method == "tfidf":
        scores_bruts = _scores_tfidf(texte, profils)
    else:
        scores_bruts = _scores_embedding(
            texte, profils, embedding_model_name
        )
    source = str(alerte.get("source") or "").upper()
    scores: dict[str, float] = {}
    declencheurs: dict[str, list[str]] = {}
    for profil, score_brut in zip(profils, scores_bruts):
        identifiant = str(profil["consultant_id"])
        seuil = str(profil["seuil_criticite_min"])
        admissible = _ORDRE_CRITICITE[criticite] >= _ORDRE_CRITICITE[seuil]
        preferences = {
            str(preference).upper()
            for preference in profil["sources_preferees"]
        }
        bonus = source_bonus if source in preferences else 0.0
        score = min(1.0, max(0.0, float(score_brut) + bonus))
        if not admissible:
            score = 0.0
        scores[identifiant] = score
        termes = _termes_declencheurs(texte, [profil]).get(identifiant, [])
        if termes and admissible:
            declencheurs[identifiant] = termes

    cibles = [
        identifiant
        for identifiant, score in sorted(
            scores.items(), key=lambda item: (-item[1], item[0])
        )
        if score >= threshold and score > 0.0
    ]
    return {
        "consultants_cibles": cibles,
        "scores_par_profil": scores,
        "termes_declencheurs": {
            identifiant: declencheurs[identifiant]
            for identifiant in cibles
            if identifiant in declencheurs
        },
        "methode_routage": method,
        "motif": (
            "Profils classés par similarité et filtrés selon le seuil métier."
            if cibles
            else "Aucun profil n’a dépassé le seuil de routage."
        ),
    }


def route_alerts(
    samples: Sequence[dict[str, Any]],
    consultants_path: str | Path,
    method: str = "tfidf",
    threshold: float = 0.1,
) -> list[dict[str, Any]]:
    """Applique la stratégie de routage à une liste d’alertes."""
    return [
        {
            **sample,
            **route_alert(
                sample,
                consultants_path,
                method=method,
                threshold=threshold,
            ),
        }
        for sample in samples
    ]


def _lire_cibles(valeur: Any) -> list[str]:
    """Convertit les cibles annotées en codes de profils."""
    if valeur is None:
        return []
    if isinstance(valeur, list):
        return [str(code).strip() for code in valeur if str(code).strip()]
    return [code.strip() for code in re.split(r"[;,]", str(valeur)) if code.strip()]


def evaluate_routing(
    samples: Sequence[dict[str, Any]],
    consultants_path: str | Path,
    method: str = "tfidf",
    threshold: float = 0.1,
    output_dir: str | Path = "reports",
) -> dict[str, Any]:
    """Évalue le routage avec les métriques multi-label partagées du dépôt."""
    from src.ml.evaluate import evaluate_multilabel

    profils = load_consultants(consultants_path)
    labels = [str(profil["consultant_id"]) for profil in profils]
    index = {label: position for position, label in enumerate(labels)}
    verites: list[list[int]] = []
    predictions: list[list[int]] = []
    for sample in samples:
        cibles = _lire_cibles(sample.get("consultants_cibles"))
        inconnues = set(cibles) - set(labels)
        if inconnues:
            raise ValueError(f"Profils inconnus dans les annotations : {sorted(inconnues)}")
        if sample.get("criticite") == "Bruit" and cibles:
            raise ValueError("Une alerte Bruit ne peut avoir de profil cible.")
        routage = route_alert(
            sample,
            consultants_path,
            method=method,
            threshold=threshold,
        )
        cibles_preduites = set(routage["consultants_cibles"])
        verites.append([int(label in cibles) for label in labels])
        predictions.append(
            [int(label in cibles_preduites) for label in labels]
        )
    return evaluate_multilabel(
        verites,
        predictions,
        labels,
        f"routing_{method}",
        output_dir,
    )


def _lire_entrees(chemin: Path) -> list[dict[str, Any]]:
    """Lit des exemples JSON ou CSV pour la commande CLI."""
    if chemin.suffix.lower() == ".json":
        with chemin.open("r", encoding="utf-8") as fichier:
            donnees: Any = json.load(fichier)
        if isinstance(donnees, list):
            lignes = donnees
        elif isinstance(donnees, dict):
            lignes = donnees.get("exemples", donnees.get("changements", []))
        else:
            raise ValueError("Le JSON doit contenir une liste de changements.")
    elif chemin.suffix.lower() == ".csv":
        with chemin.open("r", encoding="utf-8-sig", newline="") as fichier:
            lignes = list(csv.DictReader(fichier))
    else:
        raise ValueError("Le fichier d’entrée doit être un CSV ou un JSON.")
    if not isinstance(lignes, list):
        raise ValueError("Le fichier d’entrée ne contient pas de liste d’alertes.")
    return lignes


def main() -> None:
    """Expose le routage via une commande locale."""
    parseur = argparse.ArgumentParser(
        description="Route des changements CIR/CII vers des profils fictifs."
    )
    parseur.add_argument("--input", required=True)
    parseur.add_argument("--method", choices=("tfidf", "embedding"), default="tfidf")
    parseur.add_argument("--threshold", type=float, default=0.1)
    parseur.add_argument("--output-dir", default="reports")
    parseur.add_argument(
        "--consultants",
        default=str(Path(__file__).resolve().parents[2] / "data" / "consultants.json"),
    )
    arguments = parseur.parse_args()
    resultats = route_alerts(
        _lire_entrees(Path(arguments.input)),
        arguments.consultants,
        arguments.method,
        arguments.threshold,
    )
    destination = Path(arguments.output_dir) / f"routing_{arguments.method}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(resultats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{len(resultats)} alertes traitées ; résultat : {destination}.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
