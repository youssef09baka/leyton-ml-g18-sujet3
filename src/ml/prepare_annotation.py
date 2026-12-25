"""Préparation reproductible des lots de données à annoter."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

COLONNES_ANNOTATION: tuple[str, ...] = (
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

ANNOTATEURS: tuple[str, ...] = ("youssef", "mouad", "nada", "asmae")


def _charger_changements(input_path: Path) -> list[dict[str, str]]:
    """Charge des changements JSON et construit leurs lignes d’annotation."""
    if not input_path.exists():
        return []

    with input_path.open("r", encoding="utf-8") as fichier:
        contenu: Any = json.load(fichier)

    if isinstance(contenu, dict):
        if "changements" in contenu:
            changements = contenu["changements"]
        elif "exemples" in contenu:
            changements = contenu["exemples"]
        else:
            raise ValueError("Le JSON doit contenir la clé « changements ».")
    else:
        changements = contenu

    if not isinstance(changements, list):
        raise ValueError("Le JSON doit contenir une liste de changements.")

    lignes: list[dict[str, str]] = []
    identifiants: set[str] = set()
    for index, changement in enumerate(changements, start=1):
        if not isinstance(changement, dict):
            raise ValueError(f"Le changement numéro {index} doit être un objet JSON.")

        source = _texte(changement.get("source"))
        date_publication = _texte(changement.get("date_publication"))
        texte_avant = _texte(changement.get("texte_avant"))
        texte_apres = _texte(changement.get("texte_apres"))
        if not source:
            raise ValueError(f"La source du changement numéro {index} est obligatoire.")
        if not texte_avant and not texte_apres:
            raise ValueError(
                f"Le changement numéro {index} doit contenir un texte avant ou après."
            )
        diff_id = _texte(changement.get("diff_id"))
        if not diff_id:
            empreinte = hashlib.sha256(
                "\0".join(
                    (source, date_publication, texte_avant, texte_apres)
                ).encode("utf-8")
            ).hexdigest()[:16]
            diff_id = f"DIFF_{empreinte}"
        if diff_id in identifiants:
            raise ValueError(f"Identifiant de diff dupliqué : {diff_id}")
        identifiants.add(diff_id)

        lignes.append(
            {
                "diff_id": diff_id,
                "source": source,
                "date_publication": date_publication,
                "texte_avant": texte_avant,
                "texte_apres": texte_apres,
                "criticite": "",
                "consultants_cibles": "",
                "commentaire": "",
                "annotateur": "",
            }
        )
    return lignes


def _texte(valeur: Any) -> str:
    """Convertit une valeur textuelle optionnelle en cellule CSV."""
    if valeur is None:
        return ""
    if not isinstance(valeur, str):
        raise ValueError("Les champs textuels des changements doivent être des chaînes.")
    return valeur


def _ecrire_csv(chemin: Path, lignes: list[dict[str, str]]) -> None:
    """Écrit les lignes d’annotation avec l’en-tête contractuel."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", encoding="utf-8", newline="") as fichier:
        redacteur = csv.DictWriter(fichier, fieldnames=COLONNES_ANNOTATION)
        redacteur.writeheader()
        redacteur.writerows(lignes)


def prepare_annotation(
    input_path: str | Path,
    output_dir: str | Path = "data/processed/annotation",
    overlap_ratio: float = 0.2,
    seed: int = 42,
) -> list[str]:
    """Crée quatre lots équilibrés et retourne les identifiants communs."""
    if not 0.0 <= overlap_ratio <= 1.0:
        raise ValueError("overlap_ratio doit être compris entre 0 et 1.")

    source = Path(input_path)
    destination = Path(output_dir)
    lignes = _charger_changements(source)
    generateur = random.Random(seed)

    nombre_commun = math.ceil(len(lignes) * overlap_ratio)
    commun = generateur.sample(lignes, nombre_commun)
    ids_communs = [ligne["diff_id"] for ligne in commun]
    ids_communs_set = set(ids_communs)
    exclusifs = [
        ligne for ligne in lignes if ligne["diff_id"] not in ids_communs_set
    ]
    generateur.shuffle(exclusifs)

    lots: dict[str, list[dict[str, str]]] = {
        annotateur: [dict(ligne) for ligne in commun]
        for annotateur in ANNOTATEURS
    }
    for index, ligne in enumerate(exclusifs):
        lots[ANNOTATEURS[index % len(ANNOTATEURS)]].append(dict(ligne))

    for annotateur, lot in lots.items():
        generateur.shuffle(lot)
        for ligne in lot:
            ligne["annotateur"] = annotateur
        _ecrire_csv(destination / f"lot_{annotateur}.csv", lot)

    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "overlap_ids.json").open(
        "w", encoding="utf-8", newline="\n"
    ) as fichier:
        json.dump(ids_communs, fichier, ensure_ascii=False, indent=2)
        fichier.write("\n")

    return ids_communs


def merge_annotations(
    input_dir: str | Path, output_csv: str | Path
) -> int:
    """Fusionne les quatre lots et conserve les annotations communes."""
    dossier = Path(input_dir)
    lignes_fusionnees: list[dict[str, str]] = []

    for annotateur in ANNOTATEURS:
        chemin = dossier / f"lot_{annotateur}.csv"
        with chemin.open("r", encoding="utf-8", newline="") as fichier:
            lecteur = csv.DictReader(fichier)
            if lecteur.fieldnames != list(COLONNES_ANNOTATION):
                raise ValueError(f"En-tête CSV invalide dans {chemin}.")
            for ligne in lecteur:
                if None in ligne or any(valeur is None for valeur in ligne.values()):
                    raise ValueError(f"Ligne CSV incomplète dans {chemin}.")
                lignes_fusionnees.append(ligne)

    _ecrire_csv(Path(output_csv), lignes_fusionnees)
    return len(lignes_fusionnees)


def main() -> None:
    """Analyse les options de ligne de commande et prépare les lots."""
    parseur = argparse.ArgumentParser(
        description="Prépare des lots CSV reproductibles pour l’annotation."
    )
    parseur.add_argument(
        "--input",
        default="data/raw/sample_corpus_fictif.json",
        help="Chemin du JSON de changements (un fichier absent produit des lots vides).",
    )
    parseur.add_argument(
        "--output-dir",
        default="data/processed/annotation",
        help="Répertoire de sortie des lots CSV et des identifiants communs.",
    )
    parseur.add_argument(
        "--overlap-ratio",
        type=float,
        default=0.2,
        help="Part du corpus annotée en commun par les quatre membres.",
    )
    parseur.add_argument("--seed", type=int, default=42, help="Graine aléatoire.")
    arguments = parseur.parse_args()

    identifiants_communs = prepare_annotation(
        input_path=arguments.input,
        output_dir=arguments.output_dir,
        overlap_ratio=arguments.overlap_ratio,
        seed=arguments.seed,
    )
    print(
        f"Lots générés dans {arguments.output_dir} ; "
        f"{len(identifiants_communs)} diffs communs."
    )


if __name__ == "__main__":
    main()
