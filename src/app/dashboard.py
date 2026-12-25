"""Tableau de bord Streamlit v1 pour la veille réglementaire CIR/CII.

Lancement : ``streamlit run src/app/dashboard.py``.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from src.app.data_loader import (
    PROFILS_CONSULTANTS,
    load_alerts,
)

CRITICITES: tuple[str, ...] = ("Critique", "Important", "Bruit")
SOURCES: tuple[str, ...] = ("BOFIP", "LEGIFRANCE", "AGENCE")
ORDRE_CRITICITE: dict[str, int] = {
    "Critique": 0,
    "Important": 1,
    "Bruit": 2,
}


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
            st.markdown(f"**Criticité :** {criticite} · **Confiance :** {confiance}")
            st.markdown(f"**Source officielle :** {alerte['source']}")
            date_publication = alerte["date_publication"] or "Non renseignée"
            st.markdown(f"**Date de publication :** {date_publication}")
            url = str(alerte["url"])
            if url:
                st.link_button("Consulter la publication", url)
            else:
                st.warning("Lien source indisponible ; provenance à vérifier.")

            st.markdown("**Passage source exact**")
            texte_cite = alerte["texte_cite"]
            if pd.notna(texte_cite) and str(texte_cite).strip():
                citation = "\n".join(
                    f"> {ligne}" for ligne in str(texte_cite).splitlines()
                )
                st.markdown(citation)
            else:
                st.error("Passage source exact indisponible ; alerte à vérifier.")

            profils = alerte["consultants_cibles"]
            affichage_profils = ", ".join(profils) if profils else "Aucun"
            st.markdown(f"**Profils ciblés :** {affichage_profils}")
            st.markdown("**Résumé des changements**")
            st.write(alerte["resume_changement"] or "Résumé non disponible.")

            st.caption("Diff visuel avant/après — À venir — #19")
            st.caption("Mots-clés explicatifs SHAP — À venir — #20")
            st.caption("Feedback consultant — À venir — #20")
            col_pertinent, col_faux_positif = st.columns(2)
            identifiant = str(alerte["alerte_id"])
            col_pertinent.button(
                "Pertinent",
                disabled=True,
                key=f"pertinent-{identifiant}",
            )
            col_faux_positif.button(
                "Faux positif",
                disabled=True,
                key=f"faux-positif-{identifiant}",
            )


def main() -> None:
    """Construit l’interface du tableau de bord Streamlit."""
    import streamlit as st

    st.set_page_config(
        page_title="Veille réglementaire CIR/CII",
        page_icon="📋",
        layout="wide",
    )
    st.title("Copilote de veille réglementaire CIR/CII")
    alertes, source_sqlite = load_alerts()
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
    _afficher_alertes(st, alertes_affichees)


if __name__ == "__main__":
    main()
