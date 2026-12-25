"""Tests hors ligne de la baseline TF-IDF de criticité."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.ml.baseline_criticite import (
    CLASSES_CRITICITE,
    construire_feature,
    load_records,
    predict_criticite,
    _split_donnees,
    train_baselines,
)


def _ecrire_corpus(chemin: Path) -> list[dict[str, str]]:
    """Écrit un petit jeu équilibré composé uniquement d’exemples fictifs."""
    modeles = {
        "Critique": (
            "Exemple fictif : une condition d’éligibilité change",
            "Exemple fictif : une nouvelle obligation s’applique",
        ),
        "Important": (
            "Exemple fictif : la notice précise un justificatif",
            "Exemple fictif : le formulaire ajoute une rubrique",
        ),
        "Bruit": (
            "Exemple fictif : correction typographique sans effet",
            "Exemple fictif : mise en page éditoriale uniquement",
        ),
    }
    records: list[dict[str, str]] = []
    for classe, phrases in modeles.items():
        for index in range(6):
            records.append(
                {
                    "source": ("BOFIP", "AGENCE", "LEGIFRANCE")[index % 3],
                    "texte_avant": f"{phrases[0]} version {index}.",
                    "texte_apres": f"{phrases[1]} variante {index}.",
                    "criticite": classe,
                }
            )
    with chemin.open("w", encoding="utf-8", newline="") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return records


def test_construire_feature_preserve_source_et_textes() -> None:
    """Les champs sources sont présents dans les features balisées."""
    feature = construire_feature(
        {
            "source": "BOFIP",
            "texte_avant": "Texte fictif avant 12 %.",
            "texte_apres": "Texte fictif après 14 %.",
        }
    )

    assert "SOURCE BOFIP" in feature
    assert "Texte fictif avant 12 %." in feature
    assert "Texte fictif après 14 %." in feature
    assert "CHANGEMENT_CHIFFRE oui" in feature


def test_chargement_json_et_fallback_petit_corpus(tmp_path: Path) -> None:
    """Le JSON d’exemples est accepté et le petit corpus signale sa limite."""
    chemin = tmp_path / "corpus.json"
    chemin.write_text(
        json.dumps(
            {
                "avertissement": "Exemples fictifs.",
                "exemples": [
                    {
                        "source": "BOFIP",
                        "texte_avant": "Texte fictif avant.",
                        "texte_apres": "Texte fictif après.",
                        "criticite": "Important",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_records(chemin)[0]["criticite"] == "Important"

    with pytest.warns(RuntimeWarning, match="ne sont pas scientifiquement"):
        _, _, mode = _split_donnees(
            ["un changement fictif"],
            ["Important"],
            42,
        )
    assert mode == "entrainement_sur_corpus_complet"


def test_entrainement_evaluation_sauvegarde_et_reproductibilite(
    tmp_path: Path,
) -> None:
    """Entraîne la baseline et génère les rapports hors des dossiers du dépôt."""
    corpus_path = tmp_path / "annotations.csv"
    records = _ecrire_corpus(corpus_path)
    output_dir = tmp_path / "rapports"
    model_dir = tmp_path / "modeles"

    resultat = train_baselines(
        corpus_path,
        output_dir=output_dir,
        model_dir=model_dir,
        seed=42,
    )

    assert resultat["best_model"] in {"tfidf_logreg", "tfidf_xgboost"}
    assert resultat["evaluation_mode"] == "holdout_stratifie"
    assert Path(resultat["model_path"]).is_file()
    assert (output_dir / "comparison_baseline.md").is_file()
    assert (output_dir / f"metrics_{resultat['best_model']}.json").is_file()
    assert (output_dir / f"confusion_matrix_{resultat['best_model']}.png").is_file()

    predictions = predict_criticite(resultat["model_path"], records[:3])
    assert len(predictions) == 3
    for prediction in predictions:
        assert prediction["criticite"] in CLASSES_CRITICITE
        assert 0.0 <= prediction["score_confiance"] <= 1.0
        assert set(prediction["probabilites_par_classe"]) == set(CLASSES_CRITICITE)

    autre = train_baselines(
        corpus_path,
        output_dir=tmp_path / "rapports_reproductibles",
        model_dir=tmp_path / "modeles_reproductibles",
        seed=42,
    )
    assert predict_criticite(autre["model_path"], records[:3]) == predictions
    assert not (Path("reports") / "metrics_tfidf_logreg.json").exists()
    assert not Path("models").exists()
