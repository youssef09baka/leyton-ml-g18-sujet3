"""Tests hors ligne des embeddings TF-IDF."""

from __future__ import annotations

import numpy as np

from src.ml.embeddings import (
    TextEmbedder,
    cosine_similarity_matrix,
    rank_most_relevant,
    semantic_deduplicate,
)


def test_encodeur_tfidf_et_matrice_cosinus_sans_modele_externe() -> None:
    """Le backend TF-IDF calcule une matrice symétrique sans chargement réseau."""
    vecteurs = TextEmbedder(backend="tfidf").encode(
        ["prototype fictif", "prototype fictif", "santé fictive"]
    )
    similarites = cosine_similarity_matrix(vecteurs)

    assert similarites.shape == (3, 3)
    assert np.allclose(similarites, similarites.T)
    assert np.isclose(similarites[0, 1], 1.0)
    assert similarites[0, 2] < 1.0


def test_dedoublonnage_semantique_tfidf_et_ranking() -> None:
    """Les doublons lexicaux sont supprimés et les candidats pertinents triés."""
    uniques = semantic_deduplicate(
        [
            "Prototype fictif pour une PME",
            "Prototype fictif pour une PME",
            "Décision fictive sur la santé",
        ],
        threshold=0.92,
        backend="tfidf",
    )
    classement = rank_most_relevant(
        "prototype PME",
        ["Sujet sans lien", "Prototype pour une PME"],
        top_k=1,
        backend="tfidf",
    )

    assert len(uniques) == 2
    assert classement[0]["index"] == 1
    assert classement[0]["score"] > 0
