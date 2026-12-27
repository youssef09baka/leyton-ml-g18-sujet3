"""Entraînement optionnel de CamemBERT pour le corpus d’annotation G18."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import train_test_split

from src.ml.baseline_criticite import CLASSES_CRITICITE, construire_feature


def calibrate_critical_threshold(
    y_true: Sequence[str],
    probabilities: Sequence[float],
    max_false_positive_rate: float = 0.05,
) -> dict[str, float]:
    """Choisit le seuil Critique maximisant le rappel sous une limite de faux positifs."""
    verites = list(y_true)
    scores = np.asarray(probabilities, dtype=float)
    if not verites or scores.ndim != 1 or len(verites) != len(scores):
        raise ValueError("Les vérités et probabilités doivent être non vides et alignées.")
    if not 0.0 <= max_false_positive_rate <= 1.0:
        raise ValueError("max_false_positive_rate doit être compris entre 0 et 1.")
    if any(classe not in CLASSES_CRITICITE for classe in verites):
        raise ValueError("y_true contient une classe de criticité inconnue.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Les probabilités doivent être finies et comprises entre 0 et 1.")
    positifs = np.asarray([classe == "Critique" for classe in verites], dtype=bool)
    negatifs = ~positifs
    if not positifs.any() or not negatifs.any():
        raise ValueError("La calibration nécessite des exemples Critique et non-Critique.")

    candidats = sorted({0.0, 1.0, *(float(score) for score in scores)})
    admissibles: list[tuple[float, float, float]] = []
    for seuil in candidats:
        predits = scores >= seuil
        rappel = float((predits & positifs).sum() / positifs.sum())
        taux_faux_positifs = float(
            (predits & negatifs).sum() / negatifs.sum()
        )
        if taux_faux_positifs <= max_false_positive_rate:
            admissibles.append((rappel, seuil, taux_faux_positifs))
    rappel, seuil, taux_faux_positifs = max(
        admissibles,
        key=lambda resultat: (resultat[0], resultat[1]),
    )
    return {
        "seuil_critique": seuil,
        "rappel_critique_validation": rappel,
        "taux_faux_positifs_validation": taux_faux_positifs,
        "taux_faux_positifs_max": max_false_positive_rate,
    }


def _lire_csv_annotes(input_csv: str | Path) -> list[dict[str, str]]:
    """Charge et valide les colonnes minimales du guide d’annotation."""
    with Path(input_csv).open("r", encoding="utf-8-sig", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        champs = set(lecteur.fieldnames or ())
        requis = {"source", "texte_avant", "texte_apres", "criticite"}
        if not requis <= champs:
            raise ValueError(
                f"Colonnes obligatoires absentes du CSV : {sorted(requis - champs)}"
            )
        enregistrements = list(lecteur)
    if not enregistrements:
        raise ValueError("Le jeu d’annotation ne contient aucune ligne.")
    for numero, record in enumerate(enregistrements, start=2):
        if record["criticite"] not in CLASSES_CRITICITE:
            raise ValueError(f"Classe inconnue à la ligne {numero}.")
    return enregistrements


def split_train_validation_test(
    labels: Sequence[str],
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Crée des partitions stratifiées indépendantes et reproductibles."""
    etiquettes = list(labels)
    comptes = {classe: etiquettes.count(classe) for classe in CLASSES_CRITICITE}
    if any(classe not in CLASSES_CRITICITE for classe in etiquettes):
        raise ValueError("Le jeu contient une classe de criticité inconnue.")
    if min(comptes.values()) < 3:
        raise ValueError(
            "Un split train/validation/test stratifié nécessite au moins "
            "trois exemples par classe."
        )

    indices = list(range(len(etiquettes)))
    taille_partition = max(
        len(CLASSES_CRITICITE),
        int(np.ceil(len(indices) * 0.2)),
    )
    indices_train_validation, indices_test = train_test_split(
        indices,
        test_size=taille_partition,
        random_state=seed,
        stratify=etiquettes,
    )
    etiquettes_train_validation = [
        etiquettes[index] for index in indices_train_validation
    ]
    taille_validation = max(
        len(CLASSES_CRITICITE),
        int(np.ceil(len(indices_train_validation) * 0.2)),
    )
    indices_train, indices_validation = train_test_split(
        indices_train_validation,
        test_size=taille_validation,
        random_state=seed + 1,
        stratify=etiquettes_train_validation,
    )
    return (
        [int(index) for index in indices_train],
        [int(index) for index in indices_validation],
        [int(index) for index in indices_test],
    )


def calibrate_threshold_and_predict_test(
    y_validation: Sequence[str],
    probabilities_validation: Sequence[float],
    probabilities_test: Sequence[Sequence[float]],
    max_false_positive_rate: float = 0.05,
) -> tuple[dict[str, float], list[str]]:
    """Calibre uniquement sur validation puis applique le seuil au test."""
    calibration = calibrate_critical_threshold(
        y_validation,
        probabilities_validation,
        max_false_positive_rate,
    )
    index_critique = CLASSES_CRITICITE.index("Critique")
    index_autres = [
        index
        for index, classe in enumerate(CLASSES_CRITICITE)
        if classe != "Critique"
    ]
    predictions: list[str] = []
    for probabilites in probabilities_test:
        if len(probabilites) != len(CLASSES_CRITICITE):
            raise ValueError("Chaque vecteur test doit contenir les trois classes.")
        if any(
            not np.isfinite(valeur) or not 0.0 <= valeur <= 1.0
            for valeur in probabilites
        ):
            raise ValueError("Les probabilités test doivent être entre 0 et 1.")
        if probabilites[index_critique] >= calibration["seuil_critique"]:
            predictions.append("Critique")
        else:
            classe_choisie = max(index_autres, key=probabilites.__getitem__)
            predictions.append(CLASSES_CRITICITE[classe_choisie])
    return calibration, predictions


def train_camembert(
    input_csv: str | Path,
    output_dir: str | Path = "reports",
    model_dir: str | Path = "models/camembert",
    *,
    model_name: str = "camembert-base",
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 8,
    max_length: int = 256,
    max_false_positive_rate: float = 0.05,
    baseline_metrics: str | Path | None = None,
) -> dict[str, Any]:
    """Fine-tune sur train, sélectionne/calibre sur val et évalue sur test."""
    if epochs <= 0 or batch_size <= 0 or max_length <= 0:
        raise ValueError("epochs, batch_size et max_length doivent être positifs.")
    enregistrements = _lire_csv_annotes(input_csv)
    etiquettes = [record["criticite"] for record in enregistrements]
    indices_train, indices_validation, indices_test = (
        split_train_validation_test(etiquettes, seed)
    )
    random.seed(seed)
    np.random.seed(seed)

    # Imports lourds différés : l’import du module et ses tests restent hors ligne.
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    index_classes = {classe: index for index, classe in enumerate(CLASSES_CRITICITE)}
    texts = [construire_feature(record) for record in enregistrements]
    encodages = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )

    class JeuTextes(torch.utils.data.Dataset):
        """Dataset PyTorch minimal construit à partir des encodages en mémoire."""

        def __init__(self, positions: Sequence[int]) -> None:
            self.positions = list(positions)

        def __len__(self) -> int:
            return len(self.positions)

        def __getitem__(self, index: int) -> dict[str, Any]:
            position = self.positions[index]
            entree = {
                nom: valeurs[position]
                for nom, valeurs in encodages.items()
            }
            entree["labels"] = torch.tensor(
                index_classes[etiquettes[position]],
                dtype=torch.long,
            )
            return entree

    modele = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(CLASSES_CRITICITE),
        id2label={index: classe for index, classe in enumerate(CLASSES_CRITICITE)},
        label2id=index_classes,
    )
    appareil = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modele.to(appareil)
    comptes_train = np.bincount(
        [index_classes[etiquettes[index]] for index in indices_train],
        minlength=len(CLASSES_CRITICITE),
    )
    poids = len(indices_train) / (
        len(CLASSES_CRITICITE) * np.maximum(comptes_train, 1)
    )
    fonction_perte = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(poids, dtype=torch.float32, device=appareil)
    )
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=2e-5)
    generateur = torch.Generator().manual_seed(seed)
    donnees_train = torch.utils.data.DataLoader(
        JeuTextes(indices_train),
        batch_size=batch_size,
        shuffle=True,
        generator=generateur,
    )
    from sklearn.metrics import f1_score

    def _probabilites_pour(positions: Sequence[int]) -> list[list[float]]:
        """Calcule les probabilités pour une partition sans modifier ses labels."""
        sorties: list[list[float]] = []
        modele.eval()
        with torch.no_grad():
            for debut in range(0, len(positions), batch_size):
                lot_positions = list(positions[debut : debut + batch_size])
                lot = {
                    nom: valeurs[lot_positions].to(appareil)
                    for nom, valeurs in encodages.items()
                }
                logits = modele(
                    input_ids=lot["input_ids"],
                    attention_mask=lot["attention_mask"],
                ).logits
                sorties.extend(torch.softmax(logits, dim=1).cpu().numpy().tolist())
        return sorties

    meilleur_f1 = -1.0
    meilleur_etat: dict[str, Any] | None = None
    for _ in range(epochs):
        modele.train()
        for lot in donnees_train:
            lot_appareil = {nom: valeur.to(appareil) for nom, valeur in lot.items()}
            optimiseur.zero_grad()
            logits = modele(
                input_ids=lot_appareil["input_ids"],
                attention_mask=lot_appareil["attention_mask"],
            ).logits
            perte = fonction_perte(logits, lot_appareil["labels"])
            perte.backward()
            optimiseur.step()
        probabilites_validation = _probabilites_pour(indices_validation)
        predictions_validation = [
            CLASSES_CRITICITE[int(np.argmax(ligne))]
            for ligne in probabilites_validation
        ]
        verites_validation = [etiquettes[index] for index in indices_validation]
        score_validation = float(
            f1_score(
                verites_validation,
                predictions_validation,
                labels=list(CLASSES_CRITICITE),
                average="macro",
                zero_division=0,
            )
        )
        if score_validation > meilleur_f1:
            meilleur_f1 = score_validation
            meilleur_etat = {
                nom: valeur.detach().cpu().clone()
                for nom, valeur in modele.state_dict().items()
            }
    if meilleur_etat is None:
        raise RuntimeError("Aucun checkpoint CamemBERT n’a été sélectionné.")
    modele.load_state_dict(meilleur_etat)

    probabilites_validation = _probabilites_pour(indices_validation)
    probabilites_test = _probabilites_pour(indices_test)
    verites_validation = [etiquettes[index] for index in indices_validation]
    index_critique = index_classes["Critique"]
    calibration, predictions_test = calibrate_threshold_and_predict_test(
        verites_validation,
        [ligne[index_critique] for ligne in probabilites_validation],
        probabilites_test,
        max_false_positive_rate,
    )
    verites_test = [etiquettes[index] for index in indices_test]

    repertoire_rapports = Path(output_dir)
    repertoire_modeles = Path(model_dir)
    repertoire_rapports.mkdir(parents=True, exist_ok=True)
    repertoire_modeles.mkdir(parents=True, exist_ok=True)
    from src.ml.evaluate import compare_models, evaluate_classifier

    scores = [[float(valeur) for valeur in ligne] for ligne in probabilites_test]
    rapport = evaluate_classifier(
        verites_test,
        predictions_test,
        list(CLASSES_CRITICITE),
        "camembert",
        repertoire_rapports,
        scores,
    )
    calibration_path = repertoire_modeles / "calibration.json"
    calibration_path.write_text(
        json.dumps(
            {
                "threshold_val": calibration["seuil_critique"],
                "calibration_validation": calibration,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    metrics_path = repertoire_rapports / "metrics_camembert.json"
    donnees_metriques = json.loads(metrics_path.read_text(encoding="utf-8"))
    donnees_metriques.update(
        {
            "seed": seed,
            "threshold_val": calibration["seuil_critique"],
            "calibration_validation": calibration,
            "test_metrics": rapport["metrics"],
            "split_sizes": {
                "train": len(indices_train),
                "validation": len(indices_validation),
                "test": len(indices_test),
            },
            "split_indices": {
                "train": indices_train,
                "validation": indices_validation,
                "test": indices_test,
            },
        }
    )
    metrics_path.write_text(
        json.dumps(donnees_metriques, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    modele.save_pretrained(repertoire_modeles / "model")
    tokenizer.save_pretrained(repertoire_modeles / "model")
    fichiers_metriques = [str(repertoire_rapports / "metrics_camembert.json")]
    if baseline_metrics is not None:
        fichiers_metriques.insert(0, str(baseline_metrics))
    compare_models(
        fichiers_metriques,
        str(repertoire_rapports / "comparison_camembert.md"),
    )
    return {
        "metrics": rapport,
        "calibration": calibration,
        "threshold_val": calibration["seuil_critique"],
        "test_metrics": rapport["metrics"],
        "split_sizes": {
            "train": len(indices_train),
            "validation": len(indices_validation),
            "test": len(indices_test),
        },
        "split_indices": {
            "train": indices_train,
            "validation": indices_validation,
            "test": indices_test,
        },
        "model_dir": str(repertoire_modeles / "model"),
        "calibration_path": str(calibration_path),
    }


def main() -> None:
    """Expose l’entraînement Kaggle/local en ligne de commande."""
    parseur = argparse.ArgumentParser(
        description="Fine-tune CamemBERT sur un CSV d’annotations G18."
    )
    parseur.add_argument("--input", required=True)
    parseur.add_argument("--output-dir", default="reports")
    parseur.add_argument("--model-dir", default="models/camembert")
    parseur.add_argument("--model-name", default="camembert-base")
    parseur.add_argument("--seed", type=int, default=42)
    parseur.add_argument("--epochs", type=int, default=3)
    parseur.add_argument("--batch-size", type=int, default=8)
    parseur.add_argument("--max-length", type=int, default=256)
    parseur.add_argument("--max-fpr", type=float, default=0.05)
    parseur.add_argument("--baseline-metrics")
    arguments = parseur.parse_args()
    resultat = train_camembert(
        arguments.input,
        arguments.output_dir,
        arguments.model_dir,
        model_name=arguments.model_name,
        seed=arguments.seed,
        epochs=arguments.epochs,
        batch_size=arguments.batch_size,
        max_length=arguments.max_length,
        max_false_positive_rate=arguments.max_fpr,
        baseline_metrics=arguments.baseline_metrics,
    )
    print(
        "Rapport CamemBERT : "
        f"{resultat['metrics']['artifacts']['matrice_confusion']}"
    )


if __name__ == "__main__":
    main()
