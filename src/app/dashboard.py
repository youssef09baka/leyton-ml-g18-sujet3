"""Tableau de bord Streamlit v1 pour la veille réglementaire CIR/CII.

Lancement : ``streamlit run src/app/dashboard.py``.
"""

from __future__ import annotations

import html
import json
import os
import sqlite3
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from src.app.data_loader import (
    PROFILS_CONSULTANTS,
    load_alerts,
    load_syntheses,
)

CRITICITES: tuple[str, ...] = ("Critique", "Important", "Bruit")
SOURCES: tuple[str, ...] = ("BOFIP", "LEGIFRANCE", "AGENCE")
ORDRE_CRITICITE: dict[str, int] = {
    "Critique": 0,
    "Important": 1,
    "Bruit": 2,
}


def _url_http_valide(url: str) -> bool:
    """Vérifie qu’un lien affiché dans le tableau de bord est HTTP(S)."""
    try:
        analysee = urlparse(url.strip())
    except ValueError:
        return False
    return analysee.scheme.lower() in {"http", "https"} and bool(analysee.netloc)


def _filtrer_alertes(
    alertes: pd.DataFrame,
    profil: str,
    criticites: list[str],
    sources: list[str],
    plage_dates: tuple[date, date],
    mot_cle: str,
) -> pd.DataFrame:
    """Applique les filtres de consultation aux alertes."""
    masque = alertes["criticite"].isin(criticites) & alertes["source"].isin(
        sources
    )
    if profil != "Tous":
        masque &= alertes["consultants_cibles"].apply(
            lambda profils: profil in profils
        )

    dates = pd.to_datetime(alertes["date_publication"], errors="coerce").dt.date
    masque &= dates.between(plage_dates[0], plage_dates[1])

    terme = mot_cle.strip().casefold()
    if terme:
        colonnes_recherche = (
            "titre",
            "source",
            "texte_avant",
            "texte_apres",
            "resume_changement",
        )
        correspondance = pd.Series(False, index=alertes.index)
        for colonne in colonnes_recherche:
            correspondance |= alertes[colonne].fillna("").str.casefold().str.contains(
                terme, regex=False
            )
        masque &= correspondance

    resultat = alertes.loc[masque].copy()
    resultat["_ordre_criticite"] = resultat["criticite"].map(ORDRE_CRITICITE)
    resultat["_date_tri"] = pd.to_datetime(
        resultat["date_publication"], errors="coerce"
    )
    return resultat.sort_values(
        ["_ordre_criticite", "_date_tri"],
        ascending=[True, False],
        na_position="last",
    ).drop(columns=["_ordre_criticite", "_date_tri"])


def _afficher_alertes(
    st: Any,
    alertes: pd.DataFrame,
    db_path: Path,
) -> None:
    """Affiche chaque alerte avec ses éléments de provenance."""
    if alertes.empty:
        st.info("Aucune alerte ne correspond à ces filtres.")
        return

    for _, alerte in alertes.iterrows():
        score = alerte["score_confiance"]
        confiance = (
            f"{float(score):.0%}" if pd.notna(score) else "non disponible"
        )
        titre = str(alerte["titre"])
        criticite = str(alerte["criticite"])
        with st.expander(f"{criticite} · Confiance {confiance} · {titre}"):
            st.text(f"Criticité : {criticite} · Confiance : {confiance}")
            st.text(f"Source : {alerte['source']}")
            date_publication = str(
                alerte["date_publication"] or "Non renseignée"
            )
            st.text(f"Date de publication : {date_publication}")
            url = str(alerte["url"])
            if _url_http_valide(url):
                st.link_button("Consulter la publication", url)
            else:
                st.warning("URL non cliquable ou invalide ; provenance à vérifier.")
                st.code(url or "URL absente")

            st.text("Passage source exact")
            texte_cite = alerte["texte_cite"]
            if pd.notna(texte_cite) and str(texte_cite).strip():
                st.code(str(texte_cite))
            else:
                st.error("Passage source exact indisponible ; alerte à vérifier.")

            profils = alerte["consultants_cibles"]
            affichage_profils = ", ".join(profils) if profils else "Aucun"
            st.text(f"Profils ciblés : {affichage_profils}")
            st.text("Résumé des changements")
            st.text(str(alerte["resume_changement"] or "Résumé non disponible."))

            st.text("Diff visuel avant / après")
            avant = html.escape(str(alerte["texte_avant"] or ""))
            apres = html.escape(str(alerte["texte_apres"] or ""))
            st.markdown(
                f"<div><del style='color:#a94442'>{avant}</del><br>"
                f"<ins style='color:#2e7d32'>{apres}</ins></div>",
                unsafe_allow_html=True,
            )
            st.text("Explicabilité")
            model_path = Path(
                os.getenv("CRITICITY_MODEL_PATH")
                or _REPOSITORY_ROOT / "models" / "tfidf_logreg.joblib"
            )
            if not model_path.is_absolute():
                model_path = _REPOSITORY_ROOT / model_path
            record = {
                "source": str(alerte["source"]),
                "texte_avant": str(alerte["texte_avant"] or ""),
                "texte_apres": str(alerte["texte_apres"] or ""),
            }
            if model_path.is_file():
                from src.ml.explain import explain_tfidf_prediction

                explication = explain_tfidf_prediction(model_path, record)
                st.json(explication)
                st.caption(
                    "Les contributions du modèle sont des indices, pas une "
                    "conclusion juridique."
                )
            else:
                from src.diff.diff_engine import compute_diff
                from src.ml.entities import extract_entities_change

                st.info(
                    "Aucun modèle TF-IDF configuré ; affichage des signaux "
                    "extraits du diff, sans explication de modèle."
                )
                st.json(
                    {
                        "diff": compute_diff(
                            record["texte_avant"],
                            record["texte_apres"],
                        ),
                        "entites": extract_entities_change(
                            record["texte_avant"],
                            record["texte_apres"],
                        ),
                    }
                )
            st.text("Décision humaine")
            col_pertinent, col_faux_positif = st.columns(2)
            identifiant = str(alerte["alerte_id"])
            bouton_actif = not bool(alerte["donnees_demo"])
            for colonne, libelle, decision in (
                (col_pertinent, "Pertinent", "Pertinent"),
                (col_faux_positif, "Faux positif", "Faux positif"),
            ):
                if colonne.button(
                    libelle,
                    disabled=not bouton_actif,
                    key=f"{libelle}-{identifiant}",
                ):
                    connexion = sqlite3.connect(str(db_path))
                    try:
                        consultation = connexion.execute(
                            """
                            SELECT c.id
                            FROM alertes a
                            JOIN consultants c ON c.id = a.consultant_id
                            WHERE a.id = ?
                            """,
                            (int(identifiant),),
                        ).fetchall()
                    finally:
                        connexion.close()
                    if consultation:
                        from src.ml.active_learning import record_human_feedback

                        for (consultant_id,) in consultation:
                            record_human_feedback(
                                db_path,
                                int(identifiant),
                                int(consultant_id),
                                decision,
                            )
                        st.success("Décision enregistrée dans la base locale.")
                    else:
                        st.error("Cette alerte ne contient aucun profil SQLite résolvable.")


def main() -> None:
    """Construit l’interface du tableau de bord Streamlit."""
    import streamlit as st

    st.set_page_config(
        page_title="Veille réglementaire CIR/CII",
        page_icon="📋",
        layout="wide",
    )
    st.title("Copilote de veille réglementaire CIR/CII")
    from src.ingestion.db import DB_PATH

    db_path = Path(os.getenv("DB_PATH") or DB_PATH)
    if not db_path.is_absolute():
        db_path = _REPOSITORY_ROOT / db_path
    alertes, source_sqlite = load_alerts(db_path)
    if not source_sqlite:
        st.warning(
            "Mode démonstration : les alertes affichées sont fictives et "
            "ne décrivent pas des règles officielles."
        )

    dates_valides = pd.to_datetime(
        alertes["date_publication"], errors="coerce"
    ).dropna()
    if dates_valides.empty:
        date_debut = date.today()
        date_fin = date.today()
    else:
        date_debut = dates_valides.min().date()
        date_fin = dates_valides.max().date()

    st.sidebar.header("Filtres")
    profil = st.sidebar.selectbox(
        "Consultant",
        ["Tous", *PROFILS_CONSULTANTS],
    )
    criticites = st.sidebar.multiselect(
        "Criticité",
        CRITICITES,
        default=["Critique", "Important"],
    )
    sources = st.sidebar.multiselect(
        "Source",
        SOURCES,
        default=list(SOURCES),
    )
    selection_dates = st.sidebar.date_input(
        "Plage de dates de publication",
        value=(date_debut, date_fin),
        min_value=date_debut,
        max_value=date_fin,
    )
    if isinstance(selection_dates, tuple) and len(selection_dates) == 2:
        plage_dates = (selection_dates[0], selection_dates[1])
    else:
        plage_dates = (date_debut, date_fin)
    mot_cle = st.sidebar.text_input("Recherche par mot-clé")

    alertes_affichees = _filtrer_alertes(
        alertes,
        profil,
        criticites,
        sources,
        plage_dates,
        mot_cle,
    )

    total = len(alertes)
    bruit_total = int(alertes["criticite"].eq("Bruit").sum())
    bruit_affiche = int(alertes_affichees["criticite"].eq("Bruit").sum())
    taux_bruit_filtre = (
        (bruit_total - bruit_affiche) / bruit_total * 100
        if bruit_total
        else 0.0
    )

    kpi_alertes, kpi_critiques, kpi_importantes, kpi_bruit = st.columns(4)
    kpi_alertes.metric("Alertes affichées", len(alertes_affichees))
    kpi_critiques.metric(
        "Critiques",
        int(alertes_affichees["criticite"].eq("Critique").sum()),
    )
    kpi_importantes.metric(
        "Importantes",
        int(alertes_affichees["criticite"].eq("Important").sum()),
    )
    kpi_bruit.metric("Taux de bruit filtré", f"{taux_bruit_filtre:.0f} %")
    st.caption(f"{total} alertes disponibles dans la source sélectionnée.")

    colonne_criticite, colonne_source = st.columns(2)
    with colonne_criticite:
        st.subheader("Répartition par criticité")
        comptes_criticite = (
            alertes_affichees["criticite"]
            .value_counts()
            .reindex(CRITICITES, fill_value=0)
            .rename_axis("Criticité")
            .to_frame("Alertes")
        )
        st.bar_chart(comptes_criticite)
    with colonne_source:
        st.subheader("Répartition par source")
        comptes_source = (
            alertes_affichees["source"]
            .value_counts()
            .reindex(SOURCES, fill_value=0)
            .rename_axis("Source")
            .to_frame("Alertes")
        )
        st.bar_chart(comptes_source)

    st.subheader("Alertes à examiner")
    _afficher_alertes(st, alertes_affichees, db_path)

    st.divider()
    st.subheader("Synthèses sourcées")
    syntheses = load_syntheses(db_path)
    if syntheses.empty:
        st.info("Aucune synthèse persistée pour le moment.")
    else:
        for _, synthese in syntheses.iterrows():
            with st.expander(
                f"{synthese['periode_debut']} → {synthese['periode_fin']} "
                f"— {synthese['statut_validation']}"
            ):
                st.code(str(synthese["contenu"]), language="markdown")
                try:
                    citations = json.loads(synthese["citations_json"])
                except (TypeError, json.JSONDecodeError) as erreur:
                    st.error(f"Les citations persistées sont illisibles : {erreur}")
                    continue
                for citation in citations:
                    st.text(
                        f"{citation.get('source', '')} — "
                        f"{citation.get('date_publication', '')}"
                    )
                    st.code(str(citation.get("texte_cite") or "Citation absente"))
                    url = str(citation.get("url") or "")
                    if _url_http_valide(url):
                        st.link_button("Consulter la source", url)
                    else:
                        st.warning("URL non cliquable ou invalide dans cette citation.")

    dates_synthese = pd.to_datetime(
        alertes["date_publication"], errors="coerce"
    ).dropna()
    if dates_synthese.empty:
        debut_synthese = date.today()
        fin_synthese = date.today()
    else:
        debut_synthese = dates_synthese.min().date()
        fin_synthese = dates_synthese.max().date()
    plage_synthese = st.date_input(
        "Période de génération (bornes inclusives)",
        value=(debut_synthese, fin_synthese),
        key="synthesis-period",
    )
    if isinstance(plage_synthese, tuple) and len(plage_synthese) == 2:
        date_debut_synthese, date_fin_synthese = plage_synthese
    else:
        date_debut_synthese = date_fin_synthese = plage_synthese
    periode_valide = date_debut_synthese <= date_fin_synthese
    if not periode_valide:
        st.error("La date de début doit précéder ou égaler la date de fin.")
    if st.button(
        "Générer une synthèse sourcée",
        disabled=not source_sqlite or not periode_valide,
    ):
        from src.synthesis.generator import generate_synthesis

        synthese = generate_synthesis(
            date_debut_synthese.isoformat(),
            date_fin_synthese.isoformat(),
            db_path,
        )
        st.success(
            f"Synthèse {synthese['id']} enregistrée comme brouillon à valider."
        )
        st.download_button(
            "Télécharger la synthèse Markdown",
            data=str(synthese["contenu"]),
            file_name=(
                f"synthese_{date_debut_synthese.isoformat()}_"
                f"{date_fin_synthese.isoformat()}.md"
            ),
            mime="text/markdown",
            key=f"download-synthesis-{synthese['id']}",
        )

    st.divider()
    st.subheader("Active Learning")
    st.caption(
        "Sélectionne les cas incertains, les désaccords ou les faux positifs "
        "pour un lot de réannotation."
    )
    annotateur = st.text_input("Annotateur (optionnel)", key="reannotation-author")
    top_k = st.number_input(
        "Nombre maximal de changements à exporter",
        min_value=1,
        max_value=500,
        value=20,
        step=1,
    )
    if st.button(
        "Préparer le lot de réannotation",
        disabled=not source_sqlite,
    ):
        from src.ml.active_learning import export_reannotation_batch

        with tempfile.TemporaryDirectory(prefix="g18-reannotation-") as temporaire:
            chemin_csv = Path(temporaire) / "lot_reannotation.csv"
            resultat = export_reannotation_batch(
                db_path,
                chemin_csv,
                top_k=int(top_k),
                annotateur=annotateur,
            )
            csv_bytes = chemin_csv.read_bytes()
        st.success(
            f"{resultat['nombre_lignes']} changements exportés ; "
            "le fichier est téléchargé sans être conservé dans le dépôt."
        )
        st.download_button(
            "Télécharger le CSV de réannotation",
            data=csv_bytes,
            file_name="lot_reannotation.csv",
            mime="text/csv",
            key="download-reannotation-csv",
        )


if __name__ == "__main__":
    main()
