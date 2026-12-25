"""Tests des métriques scientifiques communes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.ml.evaluate import (
    compare_models,
    compute_inter_annotator_kappa,
    evaluate_classifier,
    evaluate_multilabel,
)


def test_kappa_vaut_un_pour_deux_annotateurs_identiques() -> None:
    """Vérifie un accord parfait entre deux annotateurs."""
    resultat = compute_inter_annotator_kappa(
        {
            "Youssef": ["Critique", "Important", "Bruit", "Critique"],
            "Mouad": ["Critique", "Important", "Bruit", "Critique"],
        }
    )

    assert resultat["pairwise"]["Youssef / Mouad"]["kappa"] == pytest.approx(1.0)
    assert resultat["mean_kappa"] == pytest.approx(1.0)
    assert resultat["interpretation"] == "Presque parfaite"

    annotations_constantes = compute_inter_annotator_kappa(
        {"A": ["Important", "Important"], "B": ["Important", "Important"]}
    )
    assert annotations_constantes["mean_kappa"] == pytest.approx(1.0)


def test_kappa_gere_un_desaccord_partiel() -> None:
    """Vérifie que le désaccord abaisse le Kappa sans invalider son calcul."""
    resultat = compute_inter_annotator_kappa(
        {
            "Nada": ["Critique", "Important", "Bruit", "Critique"],
            "Asmae": ["Critique", "Bruit", "Bruit", "Important"],
        }
    )

    assert resultat["pairwise"]["Nada / Asmae"]["kappa"] < 1.0
    assert resultat["mean_kappa"] == pytest.approx(
        resultat["pairwise"]["Nada / Asmae"]["kappa"]
    )


def test_evaluate_classifier_genere_json_et_matrice(tmp_path: Path) -> None:
    """Vérifie les métriques JSON et la matrice de confusion sans probabilités."""
    resultat = evaluate_classifier(
        ["A", "B", "A", "B"],
        ["A", "B", "B", "B"],
        ["A", "B"],
        "baseline",
        output_dir=tmp_path,
    )

    assert resultat["metrics"]["accuracy"] == pytest.approx(0.75)
    assert resultat["confusion_matrix"] == [[1, 1], [0, 2]]
    assert (tmp_path / "metrics_baseline.json").is_file()
    assert (tmp_path / "confusion_matrix_baseline.png").is_file()
    assert resultat["artifacts"]["courbe_precision_rappel"] is None


def test_evaluate_classifier_genere_courbe_precision_rappel(
    tmp_path: Path,
) -> None:
    """Vérifie la génération de courbes si les colonnes de scores correspondent."""
    evaluate_classifier(
        ["A", "B", "C", "A", "B", "C"],
        ["A", "B", "B", "A", "C", "C"],
        ["A", "B", "C"],
        "camembert",
        output_dir=tmp_path,
        y_proba=np.asarray(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.7, 0.2],
                [0.2, 0.6, 0.2],
                [0.7, 0.2, 0.1],
                [0.2, 0.3, 0.5],
                [0.1, 0.2, 0.7],
            ]
        ),
    )

    assert (tmp_path / "pr_curve_camembert.png").is_file()


def test_evaluate_multilabel_calcule_les_metriques_exactes(
    tmp_path: Path,
) -> None:
    """Vérifie les métriques multi-label sur un exemple déterministe."""
    resultat = evaluate_multilabel(
        y_true=[[1, 0], [0, 1]],
        y_pred=[[1, 0], [1, 1]],
        labels=["CIR_IT_IA", "CII_PME"],
        model_name="routage",
        output_dir=tmp_path,
    )

    assert resultat["metrics"]["f1_micro"] == pytest.approx(0.8)
    assert resultat["metrics"]["f1_macro"] == pytest.approx(5 / 6)
    assert resultat["metrics"]["f1_samples"] == pytest.approx(5 / 6)
    assert resultat["metrics"]["hamming_loss"] == pytest.approx(0.25)
    assert (tmp_path / "metrics_routage.json").is_file()


def test_compare_models_genere_un_tableau_markdown(tmp_path: Path) -> None:
    """Vérifie que les rapports JSON sont synthétisés dans un tableau."""
    rapport = tmp_path / "metrics.json"
    rapport.write_text(
        json.dumps(
            {
                "model_name": "Baseline",
                "metrics": {
                    "accuracy": 0.8,
                    "precision_macro": 0.75,
                    "recall_macro": 0.7,
                    "f1_macro": 0.72,
                    "f1_weighted": 0.78,
                },
            }
        ),
        encoding="utf-8",
    )
    sortie = tmp_path / "comparaison.md"

    compare_models([str(rapport)], str(sortie))

    contenu = sortie.read_text(encoding="utf-8")
    assert "| Modèle | Accuracy |" in contenu
    assert "| Baseline | 0.8000 |" in contenu
