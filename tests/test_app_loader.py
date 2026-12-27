"""Tests du chargement des alertes pour le tableau de bord."""

from __future__ import annotations

import sqlite3
import os
import subprocess
import sys
from pathlib import Path

from src.app.data_loader import COLONNES_ALERTES, load_alerts


def _creer_base_minimale(chemin: Path) -> None:
    """Crée un petit schéma de test compatible avec les jointures du dashboard."""
    connexion = sqlite3.connect(chemin)
    try:
        connexion.executescript(
            """
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY,
                titre TEXT,
                source TEXT NOT NULL,
                url TEXT NOT NULL,
                date_publication TEXT
            );
            CREATE TABLE changements (
                id INTEGER PRIMARY KEY,
                document_id INTEGER NOT NULL,
                texte_avant TEXT,
                texte_apres TEXT,
                FOREIGN KEY(document_id) REFERENCES documents(id)
            );
            CREATE TABLE consultants (
                id INTEGER PRIMARY KEY,
                code_profil TEXT NOT NULL
            );
            CREATE TABLE alertes (
                id INTEGER PRIMARY KEY,
                changement_id INTEGER NOT NULL,
                consultant_id INTEGER NOT NULL,
                classe_criticite TEXT NOT NULL,
                score_criticite REAL,
                explication TEXT,
                texte_cite TEXT NOT NULL,
                FOREIGN KEY(changement_id) REFERENCES changements(id),
                FOREIGN KEY(consultant_id) REFERENCES consultants(id)
            );
            INSERT INTO documents
                (id, titre, source, url, date_publication)
            VALUES
                (10, 'Alerte de test', 'BOFIP',
                 'https://example.invalid/test', '2026-12-01');
            INSERT INTO changements
                (id, document_id, texte_avant, texte_apres)
            VALUES
                (20, 10, 'Texte avant fictif', 'Passage source exact fictif');
            INSERT INTO consultants (id, code_profil)
            VALUES (30, 'CIR_IT_IA');
            INSERT INTO alertes
                (id, changement_id, consultant_id, classe_criticite,
                 score_criticite, explication, texte_cite)
            VALUES
                (40, 20, 30, 'Critique', 0.9, 'Résumé depuis SQLite',
                 'Passage source exact fictif');
            """
        )
        connexion.commit()
    finally:
        connexion.close()


def test_base_absente_utilise_le_jeu_de_demo(tmp_path: Path) -> None:
    """Vérifie le fallback sur huit alertes si le fichier SQLite manque."""
    alertes, source_sqlite = load_alerts(tmp_path / "absente.db")

    assert source_sqlite is False
    assert len(alertes) == 8
    assert alertes["donnees_demo"].all()
    assert alertes["texte_cite"].notna().all()
    assert alertes["texte_cite"].str.strip().ne("").all()
    assert alertes["texte_cite"].str.contains(
        "fictif|EXEMPLE", case=False, regex=True
    ).all()
    assert all(
        citation in texte_apres
        for citation, texte_apres in zip(
            alertes["texte_cite"], alertes["texte_apres"]
        )
    )
    assert all(
        str(url).startswith("https://example.invalid/")
        for url in alertes["url"]
    )
    assert {"Critique", "Important", "Bruit"} <= set(alertes["criticite"])


def test_schema_du_dataframe_est_stable(tmp_path: Path) -> None:
    """Vérifie l’ordre et le nom exact des colonnes standardisées."""
    alertes, _ = load_alerts(tmp_path / "absente.db")

    assert tuple(alertes.columns) == COLONNES_ALERTES


def test_charge_les_alertes_depuis_une_base_temporaire(tmp_path: Path) -> None:
    """Vérifie les jointures SQLite et la provenance retournée."""
    chemin = tmp_path / "veille_test.db"
    _creer_base_minimale(chemin)

    alertes, source_sqlite = load_alerts(chemin)

    assert source_sqlite is True
    assert len(alertes) == 1
    alerte = alertes.iloc[0]
    assert alerte["alerte_id"] == 40
    assert alerte["titre"] == "Alerte de test"
    assert alerte["source"] == "BOFIP"
    assert alerte["date_publication"] == "2026-12-01"
    assert alerte["texte_cite"] == "Passage source exact fictif"
    assert str(alerte["texte_cite"]).strip()
    assert alerte["consultants_cibles"] == ["CIR_IT_IA"]
    assert alerte["resume_changement"] == "Résumé depuis SQLite"
    assert not bool(alerte["donnees_demo"])


def test_base_existante_sans_tables_utilise_le_jeu_de_demo(
    tmp_path: Path,
) -> None:
    """Vérifie le fallback si la base existe mais n’a pas encore son schéma."""
    chemin = tmp_path / "vide.db"
    sqlite3.connect(chemin).close()

    alertes, source_sqlite = load_alerts(chemin)

    assert source_sqlite is False
    assert len(alertes) == 8


def test_dashboard_s_importe_quand_sys_path_pointe_sur_src_app(
    tmp_path: Path,
) -> None:
    """Le script Streamlit initialise ses imports depuis src/app."""
    racine = Path(__file__).resolve().parents[1]
    script = """
import sys
from pathlib import Path
racine = Path(sys.argv[1]).resolve()
sys.path[:] = [
    entree for entree in sys.path
    if not entree or Path(entree).resolve() != racine
]
sys.path.insert(0, str(racine / "src" / "app"))
import runpy
runpy.run_path(
    str(racine / "src" / "app" / "dashboard.py"),
    run_name="dashboard_import_probe",
)
import src.app.dashboard
"""
    environnement = os.environ.copy()
    environnement["PYTHONDONTWRITEBYTECODE"] = "1"
    environnement.pop("PYTHONPATH", None)
    resultat = subprocess.run(
        [sys.executable, "-c", script, str(racine)],
        cwd=tmp_path,
        env=environnement,
        capture_output=True,
        text=True,
        check=False,
    )

    assert resultat.returncode == 0, resultat.stderr
