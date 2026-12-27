"""Planification reproductible des vérifications de sources."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Mapping

from src.ingestion.db import get_connection, init_db

Frequence = Literal[
    "quotidien",
    "hebdomadaire",
    "mensuel",
    "trimestriel",
    "annuel",
]
StatutSynchronisation = Literal[
    "OK",
    "NOT_MODIFIED",
    "SKIPPED",
    "BLOCKED",
    "ERROR",
]

INTERVALLES_FREQUENCE: dict[str, timedelta] = {
    "quotidien": timedelta(days=1),
    "hebdomadaire": timedelta(days=7),
    "mensuel": timedelta(days=30),
    "trimestriel": timedelta(days=90),
    "annuel": timedelta(days=365),
}


def _maintenant_utc(valeur: datetime | None) -> datetime:
    """Normalise une heure donnée en UTC pour comparer les échéances."""
    instant = valeur or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        return instant.replace(tzinfo=timezone.utc)
    return instant.astimezone(timezone.utc)


def _lire_valeur(
    state: Mapping[str, Any] | sqlite3.Row | None,
    cle: str,
) -> Any:
    """Lit une clé dans un mapping ou une ligne SQLite, si elle existe."""
    if state is None:
        return None
    try:
        return state[cle]
    except (KeyError, IndexError):
        return None


def _lire_date(valeur: Any) -> datetime | None:
    """Convertit une date ISO SQLite en instant UTC."""
    if valeur is None or valeur == "":
        return None
    if isinstance(valeur, datetime):
        return _maintenant_utc(valeur)
    if not isinstance(valeur, str):
        raise TypeError("Les dates d’état doivent être des chaînes ISO ou datetime.")
    try:
        return _maintenant_utc(datetime.fromisoformat(valeur.replace("Z", "+00:00")))
    except ValueError as erreur:
        raise ValueError(f"Date d’état invalide : {valeur!r}.") from erreur


def _intervalle(frequence: str) -> timedelta:
    """Retourne l’intervalle d’une fréquence validée."""
    try:
        return INTERVALLES_FREQUENCE[frequence]
    except KeyError as erreur:
        raise ValueError(f"Fréquence inconnue : {frequence!r}.") from erreur


def compute_next_check_at(
    state: Mapping[str, Any] | sqlite3.Row | None,
    frequence: Frequence | str,
    now: datetime | None = None,
) -> datetime:
    """Calcule la prochaine vérification à partir de la dernière tentative."""
    intervalle = _intervalle(frequence)
    instant = _maintenant_utc(now)
    derniere_verification = _lire_date(_lire_valeur(state, "last_checked_at"))
    if derniere_verification is None:
        return instant
    return derniere_verification + intervalle


def is_source_due(
    state: Mapping[str, Any] | sqlite3.Row | None,
    frequence: Frequence | str,
    now: datetime | None = None,
    force: bool = False,
) -> bool:
    """Indique si une source est arrivée à échéance ou forcée."""
    _intervalle(frequence)
    if force:
        return True
    return _maintenant_utc(now) >= compute_next_check_at(state, frequence, now)


def get_source_sync_state(
    db_path: str | Path,
    source_id: str,
) -> dict[str, Any] | None:
    """Charge l’état de synchronisation d’une source, s’il existe."""
    connexion = get_connection(db_path)
    try:
        connexion.row_factory = sqlite3.Row
        ligne = connexion.execute(
            "SELECT * FROM source_sync_state WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        return dict(ligne) if ligne is not None else None
    finally:
        connexion.close()


def record_sync_result(
    db_path: str | Path,
    source_id: str,
    type_source: str,
    frequence: Frequence | str,
    status: StatutSynchronisation | str,
    *,
    now: datetime | None = None,
    etag: str | None = None,
    last_modified: str | None = None,
    last_content_hash: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Persiste l’état technique sans altérer les tables métier."""
    if not source_id.strip():
        raise ValueError("source_id ne peut pas être vide.")
    _intervalle(frequence)
    statuts_valides = {"OK", "NOT_MODIFIED", "SKIPPED", "BLOCKED", "ERROR"}
    if status not in statuts_valides:
        raise ValueError(f"Statut de synchronisation inconnu : {status!r}.")
    instant = _maintenant_utc(now).isoformat()
    succes = status in {"OK", "NOT_MODIFIED"}
    echec = status in {"BLOCKED", "ERROR"}

    init_db(db_path)
    connexion = get_connection(db_path)
    try:
        connexion.row_factory = sqlite3.Row
        with connexion:
            ancienne_ligne = connexion.execute(
                "SELECT * FROM source_sync_state WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            ancienne = dict(ancienne_ligne) if ancienne_ligne is not None else {}
            nouvel_etat = {
                "source_id": source_id,
                "type_source": type_source,
                "frequence": frequence,
                "last_checked_at": instant,
                "last_success_at": (
                    instant
                    if succes
                    else ancienne.get("last_success_at")
                ),
                "last_status": status,
                "etag": etag if etag is not None else ancienne.get("etag"),
                "last_modified": (
                    last_modified
                    if last_modified is not None
                    else ancienne.get("last_modified")
                ),
                "last_content_hash": (
                    last_content_hash
                    if last_content_hash is not None
                    else ancienne.get("last_content_hash")
                ),
                "consecutive_failures": (
                    0
                    if succes
                    else int(ancienne.get("consecutive_failures", 0))
                    + int(echec)
                ),
                "last_error": (
                    None
                    if succes
                    else error
                    if echec
                    else ancienne.get("last_error")
                ),
            }
            connexion.execute(
                """
                INSERT INTO source_sync_state (
                    source_id, type_source, frequence, last_checked_at,
                    last_success_at, last_status, etag, last_modified,
                    last_content_hash, consecutive_failures, last_error
                ) VALUES (
                    :source_id, :type_source, :frequence, :last_checked_at,
                    :last_success_at, :last_status, :etag, :last_modified,
                    :last_content_hash, :consecutive_failures, :last_error
                )
                ON CONFLICT(source_id) DO UPDATE SET
                    type_source = excluded.type_source,
                    frequence = excluded.frequence,
                    last_checked_at = excluded.last_checked_at,
                    last_success_at = excluded.last_success_at,
                    last_status = excluded.last_status,
                    etag = excluded.etag,
                    last_modified = excluded.last_modified,
                    last_content_hash = excluded.last_content_hash,
                    consecutive_failures = excluded.consecutive_failures,
                    last_error = excluded.last_error
                """,
                nouvel_etat,
            )
        return nouvel_etat
    finally:
        connexion.close()
