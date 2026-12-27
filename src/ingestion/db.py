"""Gestion locale de la base SQLite du copilote de veille réglementaire."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union

from dotenv import load_dotenv

load_dotenv()

DB_PATH: str = os.getenv("DB_PATH") or "data/veille.db"
Chemin = Union[str, Path]

_SOURCES = {"BOFIP", "LEGIFRANCE", "AGENCE"}
_CRITICITES = {"Critique", "Important", "Bruit"}
_PROFILS = {
    "CIR_IT_IA",
    "CIR_BIOTECH_SANTE",
    "CII_PME",
    "CONTROLE_FISCAL",
}

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY,
        source TEXT NOT NULL,
        url TEXT NOT NULL UNIQUE,
        titre TEXT,
        date_publication TEXT,
        date_premiere_collecte TEXT,
        date_derniere_collecte TEXT,
        actif INTEGER NOT NULL DEFAULT 1 CHECK (actif IN (0, 1))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS document_versions (
        id INTEGER PRIMARY KEY,
        document_id INTEGER NOT NULL REFERENCES documents(id),
        numero_version INTEGER NOT NULL,
        date_collecte TEXT NOT NULL,
        contenu_brut TEXT,
        contenu_normalise TEXT,
        empreinte_contenu TEXT NOT NULL,
        format_source TEXT,
        UNIQUE (document_id, numero_version),
        UNIQUE (document_id, empreinte_contenu)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS changements (
        id INTEGER PRIMARY KEY,
        document_id INTEGER NOT NULL REFERENCES documents(id),
        version_avant_id INTEGER REFERENCES document_versions(id),
        version_apres_id INTEGER NOT NULL REFERENCES document_versions(id),
        texte_avant TEXT,
        texte_apres TEXT,
        type_changement TEXT NOT NULL
            CHECK (type_changement IN ('ajout', 'modification', 'suppression')),
        date_detection TEXT NOT NULL,
        empreinte_diff TEXT NOT NULL,
        UNIQUE (document_id, empreinte_diff)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS consultants (
        id INTEGER PRIMARY KEY,
        code_profil TEXT NOT NULL UNIQUE,
        libelle TEXT NOT NULL,
        description TEXT,
        pole TEXT NOT NULL,
        mots_cles_prioritaires_json TEXT NOT NULL,
        sources_preferees_json TEXT NOT NULL,
        seuil_criticite_min TEXT NOT NULL
            CHECK (seuil_criticite_min IN ('Important', 'Critique')),
        actif INTEGER NOT NULL DEFAULT 1 CHECK (actif IN (0, 1))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS alertes (
        id INTEGER PRIMARY KEY,
        changement_id INTEGER NOT NULL REFERENCES changements(id),
        consultant_id INTEGER NOT NULL REFERENCES consultants(id),
        classe_criticite TEXT NOT NULL
            CHECK (classe_criticite IN ('Critique', 'Important', 'Bruit')),
        score_criticite REAL,
        score_routage REAL,
        texte_cite TEXT NOT NULL,
        explication TEXT,
        statut TEXT NOT NULL DEFAULT 'A_TRAITER'
            CHECK (statut IN ('A_TRAITER', 'PERTINENT', 'FAUX_POSITIF', 'TRAITEE')),
        date_creation TEXT NOT NULL,
        date_decision TEXT,
        UNIQUE (changement_id, consultant_id),
        UNIQUE (id, consultant_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS feedbacks (
        id INTEGER PRIMARY KEY,
        alerte_id INTEGER NOT NULL,
        consultant_id INTEGER NOT NULL REFERENCES consultants(id),
        decision TEXT NOT NULL CHECK (decision IN ('Pertinent', 'Faux positif')),
        commentaire_anonymise TEXT,
        date_feedback TEXT NOT NULL,
        version_modele TEXT,
        FOREIGN KEY (alerte_id, consultant_id)
            REFERENCES alertes(id, consultant_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS syntheses (
        id INTEGER PRIMARY KEY,
        periode_debut TEXT NOT NULL,
        periode_fin TEXT NOT NULL,
        date_generation TEXT NOT NULL,
        contenu TEXT NOT NULL,
        citations_json TEXT NOT NULL,
        statut_validation TEXT NOT NULL DEFAULT 'BROUILLON'
            CHECK (statut_validation IN ('BROUILLON', 'A_VALIDER', 'VALIDEE', 'REJETEE')),
        version_generateur TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS source_sync_state (
        source_id TEXT PRIMARY KEY,
        type_source TEXT NOT NULL,
        frequence TEXT NOT NULL,
        last_checked_at TEXT,
        last_success_at TEXT,
        last_status TEXT CHECK (
            last_status IN (
                'OK', 'NOT_MODIFIED', 'SKIPPED', 'BLOCKED', 'ERROR'
            )
        ),
        etag TEXT,
        last_modified TEXT,
        last_content_hash TEXT,
        consecutive_failures INTEGER NOT NULL DEFAULT 0
            CHECK (consecutive_failures >= 0),
        last_error TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_document_versions_document_numero
        ON document_versions(document_id, numero_version)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_changements_document_detection
        ON changements(document_id, date_detection)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_alertes_statut_creation
        ON alertes(statut, date_creation)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_alertes_consultant_statut
        ON alertes(consultant_id, statut)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_feedbacks_alerte_date
        ON feedbacks(alerte_id, date_feedback)
    """,
)


def get_connection(db_path: Chemin = DB_PATH) -> sqlite3.Connection:
    """Ouvre une connexion SQLite et active les clés étrangères."""
    chemin = str(db_path)
    if chemin != ":memory:":
        Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    connexion = sqlite3.connect(chemin)
    connexion.execute("PRAGMA foreign_keys = ON")
    return connexion


def init_db(db_path: Chemin = DB_PATH) -> None:
    """Crée les tables et index définis dans le contrat d'architecture."""
    connexion = get_connection(db_path)
    try:
        with connexion:
            for instruction in _SCHEMA:
                connexion.execute(instruction)
    finally:
        connexion.close()


def seed_consultants(json_path: Chemin, db_path: Chemin = DB_PATH) -> int:
    """Insère ou actualise les profils fictifs depuis un fichier JSON."""
    with Path(json_path).open("r", encoding="utf-8") as fichier:
        profils: Any = json.load(fichier)
    if not isinstance(profils, list):
        raise ValueError("Le fichier des consultants doit contenir une liste JSON.")

    lignes: list[tuple[str, str, str, str, str, str, str, int]] = []
    champs_requis = {
        "consultant_id",
        "nom_fictif",
        "pole",
        "description_metier",
        "mots_cles_prioritaires",
        "sources_preferees",
        "seuil_criticite_min",
    }
    for profil in profils:
        if not isinstance(profil, dict) or not champs_requis.issubset(profil):
            raise ValueError(
                "Chaque consultant doit fournir tous les champs du référentiel."
            )
        code_profil = profil["consultant_id"]
        if (
            not isinstance(code_profil, str)
            or code_profil not in _PROFILS
            or not isinstance(profil["nom_fictif"], str)
            or not profil["nom_fictif"]
        ):
            raise ValueError("L'identifiant ou le nom fictif du consultant est invalide.")
        mots_cles = profil["mots_cles_prioritaires"]
        sources = profil["sources_preferees"]
        if not isinstance(mots_cles, list) or not all(
            isinstance(mot, str) and mot for mot in mots_cles
        ):
            raise ValueError("Les mots-clés prioritaires doivent être une liste de textes.")
        if (
            not isinstance(sources, list)
            or not sources
            or not all(isinstance(source, str) for source in sources)
            or not set(sources).issubset(_SOURCES)
        ):
            raise ValueError("Les sources préférées doivent être des sources autorisées.")
        seuil = profil["seuil_criticite_min"]
        if not isinstance(seuil, str) or seuil not in {"Important", "Critique"}:
            raise ValueError("Le seuil minimal doit être Important ou Critique.")
        lignes.append(
            (
                str(code_profil),
                str(profil["nom_fictif"]),
                str(profil["description_metier"]),
                str(profil["pole"]),
                json.dumps(mots_cles, ensure_ascii=False),
                json.dumps(sources, ensure_ascii=False),
                str(seuil),
                1,
            )
        )

    connexion = get_connection(db_path)
    try:
        with connexion:
            connexion.executemany(
                """
                INSERT INTO consultants (
                    code_profil, libelle, description, pole,
                    mots_cles_prioritaires_json, sources_preferees_json,
                    seuil_criticite_min, actif
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(code_profil) DO UPDATE SET
                    libelle = excluded.libelle,
                    description = excluded.description,
                    pole = excluded.pole,
                    mots_cles_prioritaires_json = excluded.mots_cles_prioritaires_json,
                    sources_preferees_json = excluded.sources_preferees_json,
                    seuil_criticite_min = excluded.seuil_criticite_min,
                    actif = excluded.actif
                """,
                lignes,
            )
    finally:
        connexion.close()
    return len(lignes)


def _empreinte(texte: str) -> str:
    """Calcule l'empreinte SHA-256 UTF-8 d'un texte."""
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()


def _charger_version(
    connexion: sqlite3.Connection,
    document_id: int,
    contenu: str,
    date_collecte: str,
) -> int:
    """Insère un instantané s'il manque et renvoie son identifiant."""
    empreinte = _empreinte(contenu)
    existante = connexion.execute(
        """
        SELECT id FROM document_versions
        WHERE document_id = ? AND empreinte_contenu = ?
        """,
        (document_id, empreinte),
    ).fetchone()
    if existante is not None:
        return int(existante[0])

    numero = connexion.execute(
        "SELECT COALESCE(MAX(numero_version), 0) + 1 FROM document_versions WHERE document_id = ?",
        (document_id,),
    ).fetchone()[0]
    curseur = connexion.execute(
        """
        INSERT INTO document_versions (
            document_id, numero_version, date_collecte, contenu_brut,
            contenu_normalise, empreinte_contenu, format_source
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (document_id, numero, date_collecte, contenu, contenu, empreinte, "JSON fictif"),
    )
    return int(curseur.lastrowid)


def seed_sample_corpus(json_path: Chemin, db_path: Chemin = DB_PATH) -> int:
    """Charge les exemples fictifs sans remplacer documents ni changements."""
    with Path(json_path).open("r", encoding="utf-8") as fichier:
        corpus: Any = json.load(fichier)
    if not isinstance(corpus, dict) or not isinstance(corpus.get("exemples"), list):
        raise ValueError("Le corpus doit être un objet JSON contenant la liste « exemples ».")

    exemples: list[dict[str, Any]] = corpus["exemples"]
    champs_requis = {
        "source",
        "titre",
        "url",
        "date_publication",
        "texte_avant",
        "texte_apres",
        "texte_cite",
        "fictif",
        "criticite",
        "score_criticite",
        "consultants_cibles",
    }
    for exemple in exemples:
        if not isinstance(exemple, dict) or not champs_requis.issubset(exemple):
            raise ValueError("Chaque exemple doit fournir ses métadonnées et ses deux textes.")
        if exemple["fictif"] is not True:
            raise ValueError("Le chargeur de corpus n'accepte que des exemples explicitement fictifs.")
        champs_textuels = (
            "source",
            "titre",
            "url",
            "texte_avant",
            "texte_apres",
        )
        if not all(isinstance(exemple[champ], str) for champ in champs_textuels):
            raise ValueError("Les métadonnées et textes du corpus doivent être des chaînes.")
        if exemple["source"] not in _SOURCES or not exemple["url"].startswith("https://example.invalid/"):
            raise ValueError("Chaque source doit être autorisée et chaque URL doit rester fictive.")
        criticite = exemple.get("criticite")
        if not isinstance(criticite, str) or criticite not in _CRITICITES:
            raise ValueError("La criticité de chaque exemple doit être Critique, Important ou Bruit.")
        texte_cite = exemple["texte_cite"]
        if (
            not isinstance(texte_cite, str)
            or not texte_cite
            or texte_cite not in exemple["texte_apres"]
        ):
            raise ValueError("La citation doit être non vide et présente exactement dans texte_apres.")
        cibles = exemple["consultants_cibles"]
        if (
            not isinstance(cibles, list)
            or not all(isinstance(cible, str) for cible in cibles)
            or not set(cibles).issubset(_PROFILS)
            or len(cibles) != len(set(cibles))
        ):
            raise ValueError("Les profils cibles doivent être une liste de profils connus sans doublon.")
        if exemple["criticite"] == "Bruit" and cibles:
            raise ValueError("Une alerte Bruit ne doit cibler aucun profil.")
        if exemple["criticite"] != "Bruit" and not cibles:
            raise ValueError("Une alerte Critique ou Important doit cibler au moins un profil.")
        score = exemple["score_criticite"]
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 1
        ):
            raise ValueError("Le score de criticité doit être compris entre 0 et 1.")

    connexion = get_connection(db_path)
    nombre_changements = 0
    try:
        with connexion:
            for exemple in exemples:
                maintenant = datetime.now(timezone.utc).isoformat()
                connexion.execute(
                    """
                    INSERT OR IGNORE INTO documents (
                        source, url, titre, date_publication,
                        date_premiere_collecte, date_derniere_collecte
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exemple["source"],
                        exemple["url"],
                        exemple["titre"],
                        exemple["date_publication"],
                        maintenant,
                        maintenant,
                    ),
                )
                document = connexion.execute(
                    "SELECT id FROM documents WHERE url = ?",
                    (exemple["url"],),
                ).fetchone()
                if document is None:
                    raise sqlite3.IntegrityError("Le document fictif n'a pas pu être retrouvé après insertion.")
                document_id = int(document[0])
                version_avant_id = _charger_version(
                    connexion, document_id, exemple["texte_avant"], maintenant
                )
                version_apres_id = _charger_version(
                    connexion, document_id, exemple["texte_apres"], maintenant
                )
                empreinte_diff = _empreinte(
                    f"{version_avant_id}\0{version_apres_id}\0"
                    f"{exemple['texte_avant']}\0{exemple['texte_apres']}"
                )
                curseur = connexion.execute(
                    """
                    INSERT OR IGNORE INTO changements (
                        document_id, version_avant_id, version_apres_id,
                        texte_avant, texte_apres, type_changement,
                        date_detection, empreinte_diff
                    ) VALUES (?, ?, ?, ?, ?, 'modification', ?, ?)
                    """,
                    (
                        document_id,
                        version_avant_id,
                        version_apres_id,
                        exemple["texte_avant"],
                        exemple["texte_apres"],
                        maintenant,
                        empreinte_diff,
                    ),
                )
                nombre_changements += max(curseur.rowcount, 0)
                changement = connexion.execute(
                    """
                    SELECT id FROM changements
                    WHERE document_id = ? AND empreinte_diff = ?
                    """,
                    (document_id, empreinte_diff),
                ).fetchone()
                if changement is None:
                    raise sqlite3.IntegrityError(
                        "Le changement fictif n'a pas pu être retrouvé après insertion."
                    )

                for code_profil in exemple["consultants_cibles"]:
                    consultant = connexion.execute(
                        "SELECT id FROM consultants WHERE code_profil = ?",
                        (code_profil,),
                    ).fetchone()
                    if consultant is None:
                        raise ValueError(
                            f"Le profil cible {code_profil} doit être chargé avant le corpus."
                        )
                    connexion.execute(
                        """
                        INSERT OR IGNORE INTO alertes (
                            changement_id, consultant_id, classe_criticite,
                            score_criticite, score_routage, texte_cite,
                            explication, statut, date_creation
                        ) VALUES (?, ?, ?, ?, NULL, ?, ?, 'A_TRAITER', ?)
                        """,
                        (
                            int(changement[0]),
                            int(consultant[0]),
                            exemple["criticite"],
                            float(score),
                            exemple["texte_cite"],
                            f"Exemple fictif : {exemple['titre']}",
                            maintenant,
                        ),
                    )
    finally:
        connexion.close()
    return nombre_changements


if __name__ == "__main__":
    racine = Path(__file__).resolve().parents[2]
    chemin_db = Path(DB_PATH)
    if not chemin_db.is_absolute():
        chemin_db = racine / chemin_db
    init_db(chemin_db)
    nombre_profils = seed_consultants(racine / "data" / "consultants.json", chemin_db)
    nombre_changements = seed_sample_corpus(
        racine / "data" / "raw" / "sample_corpus_fictif.json",
        chemin_db,
    )
    print(f"Base initialisée ; {nombre_profils} profils chargés, {nombre_changements} changements ajoutés.")
