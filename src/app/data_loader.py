"""Chargement uniforme des alertes depuis SQLite ou un jeu de démonstration."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

COLONNES_ALERTES: tuple[str, ...] = (
    "alerte_id",
    "changement_id",
    "titre",
    "criticite",
    "score_confiance",
    "source",
    "date_publication",
    "url",
    "texte_cite",
    "consultants_cibles",
    "texte_avant",
    "texte_apres",
    "resume_changement",
    "donnees_demo",
)

PROFILS_CONSULTANTS: tuple[str, ...] = (
    "CIR_IT_IA",
    "CIR_BIOTECH_SANTE",
    "CII_PME",
    "CONTROLE_FISCAL",
)

_COLONNES_REQUISES: dict[str, set[str]] = {
    "alertes": {
        "id",
        "changement_id",
        "consultant_id",
        "classe_criticite",
        "score_criticite",
        "explication",
        "texte_cite",
    },
    "changements": {
        "id",
        "document_id",
        "texte_avant",
        "texte_apres",
    },
    "documents": {"id", "titre", "source", "url", "date_publication"},
    "consultants": {"id", "code_profil"},
}

_ALERTES_DEMO: tuple[dict[str, Any], ...] = (
    {
        "alerte_id": "DEMO-001",
        "changement_id": "DEMO-DIFF-001",
        "titre": "[Fictif] Modification simulée d’un critère technique",
        "criticite": "Critique",
        "score_confiance": 0.94,
        "source": "BOFIP",
        "date_publication": "2026-12-12",
        "url": "https://example.invalid/bofip/criteres-simules",
        "texte_cite": "EXEMPLE fictif : un critère technique est précisé.",
        "consultants_cibles": ["CIR_IT_IA", "CONTROLE_FISCAL"],
        "texte_avant": "EXEMPLE fictif : le critère technique n’est pas détaillé.",
        "texte_apres": "EXEMPLE fictif : un critère technique est précisé.",
        "resume_changement": (
            "Simulation d’une précision de fond susceptible de modifier "
            "l’analyse d’un dossier."
        ),
        "donnees_demo": True,
    },
    {
        "alerte_id": "DEMO-002",
        "changement_id": "DEMO-DIFF-002",
        "titre": "[Fictif] Échéance illustrative déplacée",
        "criticite": "Critique",
        "score_confiance": 0.89,
        "source": "LEGIFRANCE",
        "date_publication": "2026-12-10",
        "url": "https://example.invalid/legifrance/echeance-simulee",
        "texte_cite": "EXEMPLE fictif : une échéance illustrative est modifiée.",
        "consultants_cibles": ["CIR_BIOTECH_SANTE", "CONTROLE_FISCAL"],
        "texte_avant": "EXEMPLE fictif : une échéance est décrite comme inchangée.",
        "texte_apres": "EXEMPLE fictif : une échéance illustrative est modifiée.",
        "resume_changement": (
            "Cas d’école d’un changement de calendrier à vérifier avant "
            "toute interprétation."
        ),
        "donnees_demo": True,
    },
    {
        "alerte_id": "DEMO-003",
        "changement_id": "DEMO-DIFF-003",
        "titre": "[Fictif] Condition de prototype précisée",
        "criticite": "Critique",
        "score_confiance": 0.91,
        "source": "AGENCE",
        "date_publication": "2026-12-08",
        "url": "https://example.invalid/agence/condition-prototype",
        "texte_cite": "EXEMPLE fictif : critère de description simulé ajouté.",
        "consultants_cibles": ["CII_PME"],
        "texte_avant": "EXEMPLE fictif : description générale du prototype.",
        "texte_apres": "EXEMPLE fictif : critère de description simulé ajouté.",
        "resume_changement": (
            "Exemple fictif d’une condition d’évaluation modifiée pour "
            "illustrer un routage CII."
        ),
        "donnees_demo": True,
    },
    {
        "alerte_id": "DEMO-004",
        "changement_id": "DEMO-DIFF-004",
        "titre": "[Fictif] Notice de justification complétée",
        "criticite": "Important",
        "score_confiance": 0.86,
        "source": "BOFIP",
        "date_publication": "2026-12-05",
        "url": "https://example.invalid/bofip/notice-illustrative",
        "texte_cite": "EXEMPLE fictif : la notice illustre une justification détaillée.",
        "consultants_cibles": ["CIR_IT_IA"],
        "texte_avant": "EXEMPLE fictif : notice sans précision de présentation.",
        "texte_apres": "EXEMPLE fictif : la notice illustre une justification détaillée.",
        "resume_changement": (
            "Précision méthodologique fictive sur la présentation d’un dossier."
        ),
        "donnees_demo": True,
    },
    {
        "alerte_id": "DEMO-005",
        "changement_id": "DEMO-DIFF-005",
        "titre": "[Fictif] Pièce de dossier explicitée",
        "criticite": "Important",
        "score_confiance": 0.82,
        "source": "LEGIFRANCE",
        "date_publication": "2026-12-03",
        "url": "https://example.invalid/legifrance/piece-simulee",
        "texte_cite": "EXEMPLE fictif : une pièce est décrite à titre illustratif.",
        "consultants_cibles": ["CIR_BIOTECH_SANTE", "CONTROLE_FISCAL"],
        "texte_avant": "EXEMPLE fictif : modalités de justification non détaillées.",
        "texte_apres": "EXEMPLE fictif : une pièce est décrite à titre illustratif.",
        "resume_changement": (
            "Cas illustratif d’une précision documentaire, sans règle réelle."
        ),
        "donnees_demo": True,
    },
    {
        "alerte_id": "DEMO-006",
        "changement_id": "DEMO-DIFF-006",
        "titre": "[Fictif] Champ de formulaire décrit",
        "criticite": "Important",
        "score_confiance": 0.78,
        "source": "AGENCE",
        "date_publication": "2026-11-29",
        "url": "https://example.invalid/agence/formulaire-fictif",
        "texte_cite": "EXEMPLE fictif : un champ est décrit pour la démonstration.",
        "consultants_cibles": ["CII_PME", "CONTROLE_FISCAL"],
        "texte_avant": "EXEMPLE fictif : formulaire de démonstration.",
        "texte_apres": "EXEMPLE fictif : un champ est décrit pour la démonstration.",
        "resume_changement": (
            "Précision de formulaire inventée pour tester l’interface."
        ),
        "donnees_demo": True,
    },
    {
        "alerte_id": "DEMO-007",
        "changement_id": "DEMO-DIFF-007",
        "titre": "[Fictif] Coquille corrigée dans un exemple",
        "criticite": "Bruit",
        "score_confiance": 0.97,
        "source": "BOFIP",
        "date_publication": "2026-11-27",
        "url": "https://example.invalid/bofip/coquille-demo",
        "texte_cite": "EXEMPLE fictif : libellé de démonstration.",
        "consultants_cibles": [],
        "texte_avant": "EXEMPLE fictif : libelé de démonstration.",
        "texte_apres": "EXEMPLE fictif : libellé de démonstration.",
        "resume_changement": "Correction typographique sans effet métier.",
        "donnees_demo": True,
    },
    {
        "alerte_id": "DEMO-008",
        "changement_id": "DEMO-DIFF-008",
        "titre": "[Fictif] Présentation d’un paragraphe ajustée",
        "criticite": "Bruit",
        "score_confiance": 0.96,
        "source": "LEGIFRANCE",
        "date_publication": "2026-11-25",
        "url": "https://example.invalid/legifrance/mise-en-page-demo",
        "texte_cite": "EXEMPLE fictif : paragraphe sur deux lignes.",
        "consultants_cibles": [],
        "texte_avant": "EXEMPLE fictif : paragraphe sur une ligne.",
        "texte_apres": "EXEMPLE fictif : paragraphe sur deux lignes.",
        "resume_changement": "Mise en page illustrative, sans changement de sens.",
        "donnees_demo": True,
    },
)


def _chemin_base(db_path: str | Path | None) -> Path:
    """Résout le chemin SQLite explicite ou celui de la configuration locale."""
    if db_path is not None:
        return Path(db_path)
    return Path(os.getenv("DB_PATH") or "data/veille.db")


def _schema_disponible(connexion: sqlite3.Connection) -> bool:
    """Vérifie que les tables et colonnes utiles au tableau de bord existent."""
    tables = {
        ligne[0]
        for ligne in connexion.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    if not set(_COLONNES_REQUISES) <= tables:
        return False

    for table, colonnes_requises in _COLONNES_REQUISES.items():
        colonnes = {
            ligne[1]
            for ligne in connexion.execute(f"PRAGMA table_info({table})")
        }
        if not colonnes_requises <= colonnes:
            return False
    return True


def _charger_sqlite(db_path: Path) -> pd.DataFrame | None:
    """Charge les alertes liées à leur changement, document et profil."""
    if not db_path.is_file():
        return None

    connexion = sqlite3.connect(str(db_path))
    connexion.row_factory = sqlite3.Row
    try:
        if not _schema_disponible(connexion):
            return None

        lignes = connexion.execute(
            """
            SELECT
                a.id AS alerte_id,
                a.changement_id AS changement_id,
                d.titre AS titre,
                a.classe_criticite AS criticite,
                a.score_criticite AS score_confiance,
                d.source AS source,
                d.date_publication AS date_publication,
                d.url AS url,
                a.texte_cite AS texte_cite,
                GROUP_CONCAT(DISTINCT c.code_profil) AS profils,
                ch.texte_avant AS texte_avant,
                ch.texte_apres AS texte_apres,
                COALESCE(
                    NULLIF(a.explication, ''),
                    NULLIF(ch.texte_apres, ''),
                    ch.texte_avant,
                    ''
                ) AS resume_changement
            FROM alertes AS a
            JOIN changements AS ch ON ch.id = a.changement_id
            JOIN documents AS d ON d.id = ch.document_id
            LEFT JOIN consultants AS c ON c.id = a.consultant_id
            GROUP BY a.id
            """
        ).fetchall()
    finally:
        connexion.close()

    if not lignes:
        return None

    alertes: list[dict[str, Any]] = []
    for ligne in lignes:
        profils = ligne["profils"]
        alertes.append(
            {
                "alerte_id": ligne["alerte_id"],
                "changement_id": ligne["changement_id"],
                "titre": ligne["titre"] or "Alerte réglementaire",
                "criticite": ligne["criticite"],
                "score_confiance": ligne["score_confiance"],
                "source": ligne["source"],
                "date_publication": ligne["date_publication"] or "",
                "url": ligne["url"] or "",
                "texte_cite": ligne["texte_cite"],
                "consultants_cibles": profils.split(",") if profils else [],
                "texte_avant": ligne["texte_avant"] or "",
                "texte_apres": ligne["texte_apres"] or "",
                "resume_changement": ligne["resume_changement"] or "",
                "donnees_demo": False,
            }
        )
    return pd.DataFrame(alertes, columns=COLONNES_ALERTES)


def _charger_demo() -> pd.DataFrame:
    """Construit un DataFrame composé exclusivement d’alertes fictives."""
    return pd.DataFrame(_ALERTES_DEMO, columns=COLONNES_ALERTES)


def load_alerts(
    db_path: str | Path | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Retourne les alertes et indique si elles proviennent de SQLite.

    Le booléen vaut ``True`` si des alertes ont été chargées depuis SQLite,
    ``False`` si le jeu fictif de démonstration est utilisé.
    """
    alertes_sqlite = _charger_sqlite(_chemin_base(db_path))
    if alertes_sqlite is not None:
        return alertes_sqlite, True
    return _charger_demo(), False


def load_syntheses(db_path: str | Path | None = None) -> pd.DataFrame:
    """Charge les synthèses persistées pour l’onglet dédié du tableau de bord."""
    chemin = _chemin_base(db_path)
    if not chemin.is_file():
        return pd.DataFrame(
            columns=[
                "id",
                "periode_debut",
                "periode_fin",
                "date_generation",
                "contenu",
                "citations_json",
                "statut_validation",
                "version_generateur",
            ]
        )
    connexion = sqlite3.connect(str(chemin))
    try:
        tables = {
            ligne[0]
            for ligne in connexion.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "syntheses" not in tables:
            return pd.DataFrame(columns=[
                "id",
                "periode_debut",
                "periode_fin",
                "date_generation",
                "contenu",
                "citations_json",
                "statut_validation",
                "version_generateur",
            ])
        connexion.row_factory = sqlite3.Row
        lignes = connexion.execute(
            """
            SELECT id, periode_debut, periode_fin, date_generation, contenu,
                   citations_json, statut_validation, version_generateur
            FROM syntheses
            ORDER BY date_generation DESC, id DESC
            """
        ).fetchall()
        return pd.DataFrame(
            [dict(ligne) for ligne in lignes],
            columns=[
                "id",
                "periode_debut",
                "periode_fin",
                "date_generation",
                "contenu",
                "citations_json",
                "statut_validation",
                "version_generateur",
            ],
        )
    finally:
        connexion.close()
