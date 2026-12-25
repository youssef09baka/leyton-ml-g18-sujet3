"""Outils communs d’évaluation des modèles de veille réglementaire."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
)


def _interpretation_kappa(score: float | None) -> str:
    """Associe un Kappa à l’interprétation qualitative de Landis et Koch."""
    if score is None or not math.isfinite(score):
        return "Indéterminée"
    if score <= 0:
        return "Faible"
    if score <= 0.20:
        return "Légère"
    if score <= 0.40:
        return "Passable"
    if score <= 0.60:
        return "Modérée"
    if score <= 0.80:
        return "Substantielle"
    return "Presque parfaite"


def compute_inter_annotator_kappa(
    annotations_by_user: dict[str, list[str]],
) -> dict[str, Any]:
    """Calcule le Kappa par paire, avec accord identique traité comme parfait."""
    if len(annotations_by_user) < 2:
        raise ValueError("Au moins deux annotateurs sont nécessaires.")

    noms = list(annotations_by_user)
    longueurs = {len(annotations_by_user[nom]) for nom in noms}
    if len(longueurs) != 1:
        raise ValueError("Tous les annotateurs doivent annoter les mêmes items.")
    if not longueurs or next(iter(longueurs)) == 0:
        raise ValueError("Les listes d’annotations ne peuvent pas être vides.")

    paires: dict[str, dict[str, Any]] = {}
    kappas_valides: list[float] = []
    for premier, second in itertools.combinations(noms, 2):
        if annotations_by_user[premier] == annotations_by_user[second]:
            kappa: float | None = 1.0
        else:
            valeur = float(
                cohen_kappa_score(
                    annotations_by_user[premier],
                    annotations_by_user[second],
                )
            )
            kappa = valeur if math.isfinite(valeur) else None
        paires[f"{premier} / {second}"] = {
            "annotateurs": [premier, second],
            "kappa": kappa,
            "interpretation": _interpretation_kappa(kappa),
        }
        if kappa is not None:
            kappas_valides.append(kappa)

    moyenne = (
        sum(kappas_valides) / len(kappas_valides)
        if kappas_valides
        else None
    )
    return {
        "pairwise": paires,
        "mean_kappa": moyenne,
        "interpretation": _interpretation_kappa(moyenne),
    }


def _valider_classification(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    model_name: str,
) -> tuple[list[str], list[str], list[str]]:
    """Valide les entrées communes aux métriques de classification."""
    verites = list(y_true)
    predictions = list(y_pred)
    classes = list(labels)
    if not verites:
        raise ValueError("Les jeux de vérité et de prédiction ne peuvent pas être vides.")
    if len(verites) != len(predictions):
        raise ValueError("y_true et y_pred doivent avoir la même longueur.")
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("labels doit contenir des classes uniques non vides.")
    classes_absentes = (set(verites) | set(predictions)) - set(classes)
    if classes_absentes:
        raise ValueError(
            f"Des classes observées sont absentes de labels : "
            f"{sorted(classes_absentes)}"
        )
    _valider_nom_modele(model_name)
    return verites, predictions, classes


def _valider_nom_modele(model_name: str) -> None:
    """Empêche les noms de modèle de sortir du répertoire de rapports."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", model_name):
        raise ValueError(
            "model_name ne peut contenir que des lettres, chiffres, « _ » et « - »."
        )


def _ecrire_json(chemin: Path, donnees: dict[str, Any]) -> None:
    """Enregistre un rapport JSON lisible en UTF-8."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", encoding="utf-8", newline="\n") as fichier:
        json.dump(donnees, fichier, ensure_ascii=False, indent=2, allow_nan=False)
        fichier.write("\n")


def _generer_matrice_confusion(
    matrice: np.ndarray,
    labels: Sequence[str],
    chemin: Path,
    model_name: str,
) -> None:
    """Enregistre une matrice de confusion lisible pour une soutenance."""
    taille = max(7.0, min(14.0, 1.15 * len(labels) + 4))
    figure, axe = plt.subplots(figsize=(taille, taille * 0.82))
    sns.heatmap(
        matrice,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="white",
        ax=axe,
    )
    axe.set_title(f"Matrice de confusion — {model_name}")
    axe.set_xlabel("Classe prédite")
    axe.set_ylabel("Classe réelle")
    figure.tight_layout()
    figure.savefig(chemin, dpi=200, bbox_inches="tight")
    plt.close(figure)


def _generer_courbes_precision_rappel(
    y_true: Sequence[str],
    labels: Sequence[str],
    y_proba: Sequence[Sequence[float]],
    chemin: Path,
) -> tuple[bool, str]:
    """Enregistre les courbes par classe si la matrice de scores est compatible."""
    probabilites = np.asarray(y_proba, dtype=float)
    if probabilites.ndim != 2 or probabilites.shape != (
        len(y_true),
        len(labels),
    ):
        return False, "dimensions incompatibles avec y_true et labels"
    if not np.isfinite(probabilites).all():
        raise ValueError("y_proba contient des valeurs non finies.")
    if ((probabilites < 0) | (probabilites > 1)).any():
        raise ValueError("Les valeurs de y_proba doivent être comprises entre 0 et 1.")

    figure, axe = plt.subplots(figsize=(8, 6))
    classes_tracees = 0
    for index, classe in enumerate(labels):
        binaire = np.asarray([valeur == classe for valeur in y_true], dtype=int)
        if binaire.sum() == 0 or binaire.sum() == len(binaire):
            continue
        precision, rappel, _ = precision_recall_curve(
            binaire, probabilites[:, index]
        )
        axe.plot(rappel, precision, linewidth=2, label=str(classe))
        classes_tracees += 1

    if classes_tracees == 0:
        plt.close(figure)
        return False, "aucune classe ne contient à la fois positifs et négatifs"

    axe.set_title("Courbes précision-rappel par classe")
    axe.set_xlabel("Rappel")
    axe.set_ylabel("Précision")
    axe.set_xlim(0, 1)
    axe.set_ylim(0, 1.02)
    axe.grid(True, linestyle="--", alpha=0.4)
    axe.legend(title="Classe", loc="best")
    figure.tight_layout()
    figure.savefig(chemin, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return True, "générées"


def evaluate_classifier(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    model_name: str,
    output_dir: str | Path = "reports",
    y_proba: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Évalue un classifieur et enregistre ses métriques et figures."""
    verites, predictions, classes = _valider_classification(
        y_true, y_pred, labels, model_name
    )
    repertoire = Path(output_dir)
    repertoire.mkdir(parents=True, exist_ok=True)

    precision, rappel, f1, support = precision_recall_fscore_support(
        verites,
        predictions,
        labels=classes,
        average=None,
        zero_division=0,
    )
    precision_macro, rappel_macro, _, _ = precision_recall_fscore_support(
        verites,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )
    precision_weighted, rappel_weighted, _, _ = precision_recall_fscore_support(
        verites,
        predictions,
        labels=classes,
        average="weighted",
        zero_division=0,
    )
    matrice = confusion_matrix(verites, predictions, labels=classes)
    metriques: dict[str, Any] = {
        "accuracy": float(accuracy_score(verites, predictions)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(rappel_macro),
        "f1_macro": float(
            f1_score(
                verites,
                predictions,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(rappel_weighted),
        "f1_weighted": float(
            f1_score(
                verites,
                predictions,
                labels=classes,
                average="weighted",
                zero_division=0,
            )
        ),
        "per_class": {
            classe: {
                "precision": float(precision[index]),
                "recall": float(rappel[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, classe in enumerate(classes)
        },
    }

    chemin_matrice = repertoire / f"confusion_matrix_{model_name}.png"
    _generer_matrice_confusion(matrice, classes, chemin_matrice, model_name)
    chemin_courbe = repertoire / f"pr_curve_{model_name}.png"
    courbe_generee = False
    statut_courbe = "non demandées"
    if y_proba is not None:
        courbe_generee, statut_courbe = _generer_courbes_precision_rappel(
            verites, classes, y_proba, chemin_courbe
        )

    resultat: dict[str, Any] = {
        "model_name": model_name,
        "type_tache": "classification",
        "labels": classes,
        "metrics": metriques,
        "confusion_matrix": matrice.tolist(),
        "artifacts": {
            "matrice_confusion": str(chemin_matrice),
            "courbe_precision_rappel": (
                str(chemin_courbe) if courbe_generee else None
            ),
        },
        "statut_courbe_precision_rappel": statut_courbe,
    }
    _ecrire_json(repertoire / f"metrics_{model_name}.json", resultat)
    return resultat


def _valider_matrice_multi_label(
    valeurs: Sequence[Sequence[int]],
    nombre_labels: int,
    nom: str,
) -> np.ndarray:
    """Valide une matrice d’indicateurs binaires multi-label."""
    matrice = np.asarray(valeurs)
    if matrice.ndim != 2 or matrice.shape[1] != nombre_labels:
        raise ValueError(
            f"{nom} doit être une matrice à {nombre_labels} colonnes."
        )
    if not np.isin(matrice, (0, 1)).all():
        raise ValueError(f"{nom} ne doit contenir que des indicateurs binaires.")
    return matrice.astype(int)


def evaluate_multilabel(
    y_true: Sequence[Sequence[int]],
    y_pred: Sequence[Sequence[int]],
    labels: Sequence[str],
    model_name: str,
    output_dir: str | Path = "reports",
) -> dict[str, Any]:
    """Évalue un modèle de routage multi-label et enregistre son rapport."""
    classes = list(labels)
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("labels doit contenir des classes uniques non vides.")
    _valider_nom_modele(model_name)
    verites = _valider_matrice_multi_label(y_true, len(classes), "y_true")
    predictions = _valider_matrice_multi_label(y_pred, len(classes), "y_pred")
    if verites.shape != predictions.shape:
        raise ValueError("y_true et y_pred doivent avoir la même forme.")
    if verites.shape[0] == 0:
        raise ValueError("Les matrices d’évaluation ne peuvent pas être vides.")

    metriques = {
        "f1_micro": float(
            f1_score(verites, predictions, average="micro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(verites, predictions, average="macro", zero_division=0)
        ),
        "f1_samples": float(
            f1_score(verites, predictions, average="samples", zero_division=0)
        ),
        "hamming_loss": float(hamming_loss(verites, predictions)),
    }
    resultat: dict[str, Any] = {
        "model_name": model_name,
        "type_tache": "multi-label",
        "labels": classes,
        "metrics": metriques,
    }
    repertoire = Path(output_dir)
    _ecrire_json(repertoire / f"metrics_{model_name}.json", resultat)
    return resultat


def _format_cellule(valeur: Any) -> str:
    """Formate une métrique ou indique qu’elle n’est pas disponible."""
    if valeur is None:
        return "—"
    try:
        nombre = float(valeur)
    except (TypeError, ValueError):
        return "—"
    return f"{nombre:.4f}" if math.isfinite(nombre) else "—"


def compare_models(metrics_files: list[str], output_md: str) -> None:
    """Génère un tableau Markdown à partir de rapports JSON de modèles."""
    if not metrics_files:
        raise ValueError("Au moins un fichier de métriques est nécessaire.")

    lignes = [
        "| Modèle | Accuracy | Précision macro | Rappel macro | F1 macro | F1 pondéré | F1 micro | F1 samples | Hamming loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fichier in metrics_files:
        chemin = Path(fichier)
        with chemin.open("r", encoding="utf-8") as source:
            rapport = json.load(source)
        metriques = rapport.get("metrics", {})
        nom = str(rapport.get("model_name", chemin.stem)).replace("|", "\\|")
        lignes.append(
            "| "
            + " | ".join(
                (
                    nom,
                    _format_cellule(metriques.get("accuracy")),
                    _format_cellule(metriques.get("precision_macro")),
                    _format_cellule(
                        metriques.get("recall_macro", metriques.get("rappel_macro"))
                    ),
                    _format_cellule(metriques.get("f1_macro")),
                    _format_cellule(metriques.get("f1_weighted")),
                    _format_cellule(metriques.get("f1_micro")),
                    _format_cellule(metriques.get("f1_samples")),
                    _format_cellule(metriques.get("hamming_loss")),
                )
            )
            + " |"
        )

    destination = Path(output_md)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lignes) + "\n", encoding="utf-8")


def _lire_csv_evaluation(
    chemin: Path,
    colonne_verite: str,
    colonne_prediction: str,
    colonnes_probabilites: list[str] | None,
) -> tuple[list[str], list[str], list[str], list[list[float]] | None]:
    """Extrait les vérités, prédictions et scores d’un CSV."""
    with chemin.open("r", encoding="utf-8-sig", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        champs = lecteur.fieldnames or []
        colonnes_requises = {colonne_verite, colonne_prediction}
        if colonnes_probabilites:
            colonnes_requises.update(colonnes_probabilites)
        absentes = colonnes_requises - set(champs)
        if absentes:
            raise ValueError(f"Colonnes absentes du CSV : {sorted(absentes)}")
        lignes = list(lecteur)

    verites = [ligne[colonne_verite] for ligne in lignes]
    predictions = [ligne[colonne_prediction] for ligne in lignes]
    classes = sorted(set(verites) | set(predictions))
    probabilites = (
        [
            [float(ligne[colonne]) for colonne in colonnes_probabilites]
            for ligne in lignes
        ]
        if colonnes_probabilites
        else None
    )
    return verites, predictions, classes, probabilites


def main() -> None:
    """Expose une démonstration ou l’évaluation d’un CSV en ligne de commande."""
    parseur = argparse.ArgumentParser(
        description="Évalue un modèle de classification ou lance une démonstration."
    )
    mode = parseur.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Exécute un jeu de démonstration.")
    mode.add_argument("--input-csv", help="CSV contenant les valeurs réelles et prédites.")
    parseur.add_argument("--true-column", default="y_true")
    parseur.add_argument("--pred-column", default="y_pred")
    parseur.add_argument(
        "--proba-columns",
        help="Noms de colonnes de probabilités, séparés par des virgules et dans l’ordre des classes.",
    )
    parseur.add_argument("--model-name", default="modele")
    parseur.add_argument("--output-dir", default="reports")
    arguments = parseur.parse_args()

    if arguments.demo:
        verites = ["Critique", "Important", "Bruit", "Critique", "Important", "Bruit"]
        predictions = ["Critique", "Important", "Important", "Critique", "Bruit", "Bruit"]
        classes = ["Critique", "Important", "Bruit"]
        probabilites = [
            [0.85, 0.10, 0.05],
            [0.10, 0.80, 0.10],
            [0.05, 0.25, 0.70],
            [0.75, 0.20, 0.05],
            [0.10, 0.55, 0.35],
            [0.05, 0.15, 0.80],
        ]
    else:
        colonnes_proba = (
            [nom.strip() for nom in arguments.proba_columns.split(",")]
            if arguments.proba_columns
            else None
        )
        verites, predictions, classes, probabilites = _lire_csv_evaluation(
            Path(arguments.input_csv),
            arguments.true_column,
            arguments.pred_column,
            colonnes_proba,
        )

    resultat = evaluate_classifier(
        verites,
        predictions,
        classes,
        arguments.model_name,
        arguments.output_dir,
        probabilites,
    )
    print(
        f"Rapport généré pour {resultat['model_name']} "
        f"dans {arguments.output_dir}."
    )


if __name__ == "__main__":
    main()
