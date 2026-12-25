"""Tests du générateur de lots d’annotation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.ml.prepare_annotation import (
    ANNOTATEURS,
    COLONNES_ANNOTATION,
    merge_annotations,
    prepare_annotation,
)


def _creer_json_changements(chemin: Path, nombre: int = 12) -> None:
    """Crée un corpus temporaire de changements fictifs."""
    changements = [
        {
            "source": ("BOFIP", "LEGIFRANCE", "AGENCE")[index % 3],
            "date_publication": f"2099-01-{index + 1:02d}",
            "texte_avant": f"EXEMPLE_fictif avant {index}",
            "texte_apres": f"EXEMPLE_fictif après {index}",
        }
        for index in range(nombre)
    ]
    chemin.write_text(
        json.dumps({"avertissement": "Corpus fictif.", "changements": changements}),
        encoding="utf-8",
    )


def _lire_lot(chemin: Path) -> list[dict[str, str]]:
    """Lit un lot CSV pour les assertions de test."""
    with chemin.open("r", encoding="utf-8", newline="") as fichier:
        return list(csv.DictReader(fichier))


def test_lots_contiennent_les_colonnes_attendues(tmp_path: Path) -> None:
    """Vérifie l’en-tête exact des quatre lots."""
    source = tmp_path / "changements.json"
    _creer_json_changements(source)

    prepare_annotation(source, tmp_path / "lots")

    for annotateur in ANNOTATEURS:
        with (tmp_path / "lots" / f"lot_{annotateur}.csv").open(
            "r", encoding="utf-8", newline=""
        ) as fichier:
            assert csv.DictReader(fichier).fieldnames == list(COLONNES_ANNOTATION)


def test_identifiants_communs_present_dans_chaque_lot(tmp_path: Path) -> None:
    """Vérifie que les quatre lots contiennent chaque diff commun."""
    source = tmp_path / "changements.json"
    dossier_lots = tmp_path / "lots"
    _creer_json_changements(source)

    ids_communs = prepare_annotation(source, dossier_lots, overlap_ratio=0.25)

    assert ids_communs
    assert json.loads((dossier_lots / "overlap_ids.json").read_text(encoding="utf-8")) == ids_communs
    for annotateur in ANNOTATEURS:
        ids_lot = {
            ligne["diff_id"]
            for ligne in _lire_lot(dossier_lots / f"lot_{annotateur}.csv")
        }
        assert set(ids_communs) <= ids_lot


def test_tailles_des_lots_sont_equilibrees(tmp_path: Path) -> None:
    """Vérifie que les tailles diffèrent d’au plus une ligne."""
    source = tmp_path / "changements.json"
    dossier_lots = tmp_path / "lots"
    _creer_json_changements(source, nombre=23)

    prepare_annotation(source, dossier_lots, overlap_ratio=0.2)

    tailles = [
        len(_lire_lot(dossier_lots / f"lot_{annotateur}.csv"))
        for annotateur in ANNOTATEURS
    ]
    assert max(tailles) - min(tailles) <= 1


def test_generation_reproductible_avec_meme_graine(tmp_path: Path) -> None:
    """Vérifie que les fichiers produits sont identiques à graine constante."""
    source = tmp_path / "changements.json"
    _creer_json_changements(source, nombre=17)
    premier = tmp_path / "premier"
    second = tmp_path / "second"

    prepare_annotation(source, premier, overlap_ratio=0.3, seed=42)
    prepare_annotation(source, second, overlap_ratio=0.3, seed=42)

    for nom in (
        *(f"lot_{annotateur}.csv" for annotateur in ANNOTATEURS),
        "overlap_ids.json",
    ):
        assert (premier / nom).read_bytes() == (second / nom).read_bytes()


def test_json_absent_produit_des_lots_vides_conformes(tmp_path: Path) -> None:
    """Vérifie qu’un chemin d’entrée absent produit les gabarits attendus."""
    dossier_lots = tmp_path / "lots"

    ids_communs = prepare_annotation(tmp_path / "absent.json", dossier_lots)

    assert ids_communs == []
    for annotateur in ANNOTATEURS:
        assert _lire_lot(dossier_lots / f"lot_{annotateur}.csv") == []


def test_fusion_conserve_les_annotations_communes_de_chaque_membre(
    tmp_path: Path,
) -> None:
    """Vérifie que la fusion conserve les lignes communes des quatre lots."""
    source = tmp_path / "changements.json"
    dossier_lots = tmp_path / "lots"
    _creer_json_changements(source, nombre=8)
    ids_communs = prepare_annotation(source, dossier_lots, overlap_ratio=0.25)

    for annotateur in ANNOTATEURS:
        chemin = dossier_lots / f"lot_{annotateur}.csv"
        lignes = _lire_lot(chemin)
        for ligne in lignes:
            if ligne["diff_id"] in ids_communs:
                ligne["criticite"] = "Important"
                ligne["commentaire"] = f"Annotation de {annotateur}"
        with chemin.open("w", encoding="utf-8", newline="") as fichier:
            redacteur = csv.DictWriter(fichier, fieldnames=COLONNES_ANNOTATION)
            redacteur.writeheader()
            redacteur.writerows(lignes)

    sortie = tmp_path / "fusion.csv"
    nombre_lignes = merge_annotations(dossier_lots, sortie)
    fusion = _lire_lot(sortie)

    assert nombre_lignes == sum(
        len(_lire_lot(dossier_lots / f"lot_{annotateur}.csv"))
        for annotateur in ANNOTATEURS
    )
    for diff_id in ids_communs:
        annotations = [ligne for ligne in fusion if ligne["diff_id"] == diff_id]
        assert len(annotations) == len(ANNOTATEURS)
        assert {ligne["annotateur"] for ligne in annotations} == set(ANNOTATEURS)
