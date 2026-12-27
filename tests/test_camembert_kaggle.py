"""Tests hors ligne des fonctions légères du script CamemBERT."""

from __future__ import annotations

import pytest

from src.ml import camembert_kaggle
from src.ml.camembert_kaggle import (
    calibrate_critical_threshold,
    calibrate_threshold_and_predict_test,
    split_train_validation_test,
)


def test_calibration_maximise_rappel_sous_contrainte_de_faux_positifs() -> None:
    """Le seuil retient un vrai Critique sans dépasser le FPR maximal."""
    resultat = calibrate_critical_threshold(
        ["Critique", "Important", "Bruit", "Critique"],
        [0.92, 0.82, 0.15, 0.71],
        max_false_positive_rate=0.0,
    )

    assert resultat == {
        "seuil_critique": 0.92,
        "rappel_critique_validation": 0.5,
        "taux_faux_positifs_validation": 0.0,
        "taux_faux_positifs_max": 0.0,
    }


def test_calibration_refuse_jeu_sans_negatifs() -> None:
    """La calibration nécessite des exemples des deux côtés de la classe."""
    with pytest.raises(ValueError, match="Critique et non-Critique"):
        calibrate_critical_threshold(["Critique"], [0.7])


def test_split_stratifie_trois_partitions_reproductibles() -> None:
    """Les partitions sont disjointes, stratifiées et déterministes."""
    labels = ["Critique"] * 6 + ["Important"] * 6 + ["Bruit"] * 6

    premiere = split_train_validation_test(labels, seed=42)
    seconde = split_train_validation_test(labels, seed=42)

    assert premiere == seconde
    train, validation, test = premiere
    assert not set(train) & set(validation)
    assert not set(train) & set(test)
    assert not set(validation) & set(test)
    for positions in premiere:
        assert {labels[index] for index in positions} == {
            "Critique",
            "Important",
            "Bruit",
        }


def test_petits_corpus_insuffisants_sont_refuses_explicitement() -> None:
    """Le découpage demande trois exemples par classe pour garder trois splits."""
    with pytest.raises(ValueError, match="au moins trois exemples par classe"):
        split_train_validation_test(
            ["Critique"] * 2 + ["Important"] * 2 + ["Bruit"] * 2
        )


def test_calibration_recoit_validation_seulement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Les scores test ne sont jamais passés à la fonction de calibration."""
    appels: list[tuple[list[str], list[float]]] = []
    calibration_origine = camembert_kaggle.calibrate_critical_threshold

    def calibration_observee(
        y_true: list[str],
        probabilities: list[float],
        max_false_positive_rate: float = 0.05,
    ) -> dict[str, float]:
        appels.append((y_true, probabilities))
        return calibration_origine(
            y_true,
            probabilities,
            max_false_positive_rate,
        )

    monkeypatch.setattr(
        camembert_kaggle,
        "calibrate_critical_threshold",
        calibration_observee,
    )
    calibration, predictions_test = calibrate_threshold_and_predict_test(
        ["Critique", "Critique", "Important", "Bruit"],
        [0.9, 0.8, 0.4, 0.3],
        [[0.79, 0.15, 0.06], [0.91, 0.04, 0.05]],
        max_false_positive_rate=0.0,
    )

    assert appels == [
        (
            ["Critique", "Critique", "Important", "Bruit"],
            [0.9, 0.8, 0.4, 0.3],
        )
    ]
    assert calibration["seuil_critique"] == 0.8
    assert predictions_test == ["Important", "Critique"]
