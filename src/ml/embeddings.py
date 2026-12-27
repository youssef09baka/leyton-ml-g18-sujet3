"""Encodage et comparaison de textes, avec un repli TF-IDF hors ligne."""

from __future__ import annotations

import re
from typing import Literal, Sequence, cast

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_MODELE_MULTILINGUE_PAR_DEFAUT = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
_MOT_TFIDF = re.compile(r"(?u)\b\w+\b")


class TextEmbedder:
    """Encode des textes par TF-IDF ou sentence-transformers à la demande."""

    def __init__(
        self,
        backend: Literal["tfidf", "sentence-transformers"] = "tfidf",
        model_name: str = _MODELE_MULTILINGUE_PAR_DEFAUT,
        allow_download: bool = False,
    ) -> None:
        """Configure le backend sans charger de modèle ni déclencher de téléchargement."""
        if backend not in {"tfidf", "sentence-transformers"}:
            raise ValueError("backend doit être « tfidf » ou « sentence-transformers ».")
        if not model_name.strip():
            raise ValueError("Le nom du modèle d’embeddings ne peut pas être vide.")
        self.backend = backend
        self.model_name = model_name
        self.allow_download = allow_download

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode les textes ; le backend dense est chargé uniquement si nécessaire."""
        corpus = [str(texte) for texte in texts]
        if not corpus:
            return np.empty((0, 0), dtype=float)
        if self.backend == "tfidf":
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                token_pattern=_MOT_TFIDF.pattern,
            )
            if not any(_MOT_TFIDF.search(texte) for texte in corpus):
                return np.zeros((len(corpus), 0), dtype=float)
            return vectorizer.fit_transform(corpus).toarray().astype(float)

        from sentence_transformers import SentenceTransformer

        modele = SentenceTransformer(
            self.model_name,
            local_files_only=not self.allow_download,
        )
        vecteurs = modele.encode(
            corpus,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecteurs, dtype=float)


def cosine_similarity_matrix(embeddings: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Retourne les similarités cosinus ; les vecteurs nuls restent à zéro."""
    matrice = np.asarray(embeddings, dtype=float)
    if matrice.ndim != 2:
        raise ValueError("embeddings doit être une matrice à deux dimensions.")
    if not np.isfinite(matrice).all():
        raise ValueError("embeddings contient des valeurs non finies.")
    if matrice.shape[1] == 0:
        return np.zeros((matrice.shape[0], matrice.shape[0]), dtype=float)
    normes = np.linalg.norm(matrice, axis=1)
    denominateur = np.outer(normes, normes)
    produits = matrice @ matrice.T
    resultat = np.zeros_like(produits, dtype=float)
    np.divide(produits, denominateur, out=resultat, where=denominateur > 0)
    return np.clip(resultat, -1.0, 1.0)


def semantic_deduplicate(
    texts: Sequence[str],
    threshold: float = 0.92,
    backend: str = "tfidf",
) -> list[str]:
    """Conserve la première occurrence de textes au-dessus du seuil de similarité."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold doit être compris entre 0 et 1.")
    corpus = [str(texte) for texte in texts]
    if not corpus:
        return []
    vecteurs = TextEmbedder(backend=cast(Literal["tfidf", "sentence-transformers"], backend)).encode(corpus)
    similarites = cosine_similarity_matrix(vecteurs)
    conserves: list[int] = []
    normalises: set[str] = set()
    for index, texte in enumerate(corpus):
        cle_exacte = " ".join(texte.casefold().split())
        if cle_exacte in normalises:
            continue
        if any(similarites[index, precedent] >= threshold for precedent in conserves):
            continue
        conserves.append(index)
        normalises.add(cle_exacte)
    return [corpus[index] for index in conserves]


def rank_most_relevant(
    query: str,
    candidates: Sequence[str],
    top_k: int = 5,
    backend: str = "tfidf",
) -> list[dict[str, str | int | float]]:
    """Classe les candidats par score cosinus, avec un ordre stable en cas d’égalité."""
    if top_k < 0:
        raise ValueError("top_k ne peut pas être négatif.")
    corpus = [str(candidat) for candidat in candidates]
    if not corpus or top_k == 0:
        return []
    vecteurs = TextEmbedder(
        backend=cast(Literal["tfidf", "sentence-transformers"], backend)
    ).encode([query, *corpus])
    similarites = cosine_similarity_matrix(vecteurs)[0, 1:]
    classement = sorted(
        range(len(corpus)),
        key=lambda index: (-float(similarites[index]), index),
    )[:top_k]
    return [
        {
            "index": index,
            "text": corpus[index],
            "score": float(similarites[index]),
        }
        for index in classement
    ]
