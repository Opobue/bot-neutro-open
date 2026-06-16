from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, cast

from .audio_storage import (
    AccessDeniedError,
    AudioSession,
    _build_usage_payload,
    _parse_flag,
    _parse_retention_days,
    _sanitize_client_meta,
)
from .config import get_audio_session_sqlite_backup_path, get_audio_session_sqlite_path
from .metrics_runtime import METRICS
from .security_ids import derive_api_key_id

_API_KEY_ID_RE = re.compile(r"^[0-9a-f]{12}$")


class SqliteAudioSessionRepository:
    def __init__(
        self,
        track_session_metrics: bool = False,
        storage_path: Optional[str] = None,
    ) -> None:
        self._retention_days = _parse_retention_days()
        self._purge_enabled = _parse_flag("AUDIO_SESSION_PURGE_ENABLED", "1")
        self._persist_transcript = _parse_flag("AUDIO_SESSION_PERSIST_TRANSCRIPT", "0")
        self._persist_reply_text = _parse_flag("AUDIO_SESSION_PERSIST_REPLY_TEXT", "0")
        self._track_session_metrics = track_session_metrics
        self._storage_path = Path(storage_path or get_audio_session_sqlite_path())
        self._init_schema()
        self._backup_if_configured()
        if self._purge_enabled:
            self.purge_expired(now=datetime.now(timezone.utc))
        elif self._track_session_metrics:
            self._update_sessions_current()

    def clear(self) -> None:
        try:
            with self._connect() as connection:
                connection.execute("DELETE FROM audio_sessions")
            if self._track_session_metrics:
                METRICS.set_audio_sessions_current(0)
        except sqlite3.Error:
            METRICS.inc_error("/audio")

    def create(self, session: AudioSession) -> AudioSession:
        now = datetime.now(timezone.utc)
        created_at = session.get("created_at")
        if not isinstance(created_at, datetime):
            created_at = now
        created_at = _as_utc(created_at)

        session_id = str(session.get("id") or session.get("session_id") or "")
        expires_at = self._build_expires_at(created_at)
        try:
            api_key_id = self._resolve_api_key_id(session)
        except ValueError:
            METRICS.inc_error("/audio")
            raise

        stored = cast(AudioSession, dict(session))
        stored["id"] = session_id
        stored["session_id"] = session_id
        stored["api_key_id"] = api_key_id
        stored["created_at"] = created_at
        stored["expires_at"] = expires_at
        stored["status"] = str(session.get("status") or "processed")
        stored["usage"] = _build_usage_payload(session)
        stored["client_meta"] = _sanitize_client_meta(session.get("client_meta"))

        if not self._persist_transcript:
            stored.pop("transcript", None)
        if not self._persist_reply_text:
            stored.pop("reply_text", None)

        if self._purge_enabled:
            self.purge_expired(now=now)

        if self._purge_enabled and expires_at <= now:
            METRICS.inc_audio_sessions_purged(1)
            if self._track_session_metrics:
                self._update_sessions_current()
            return stored

        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO audio_sessions (
                        id,
                        session_id,
                        corr_id,
                        api_key_id,
                        user_external_id,
                        created_at,
                        expires_at,
                        sensitive_expires_at,
                        status,
                        request_mime_type,
                        request_duration_seconds,
                        transcript,
                        reply_text,
                        tts_available,
                        tts_storage_ref,
                        usage_stt_ms,
                        usage_llm_ms,
                        usage_tts_ms,
                        usage_total_ms,
                        provider_stt,
                        provider_llm,
                        provider_tts,
                        usage_json,
                        client_meta_json,
                        meta_tags_json
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        session_id,
                        session_id,
                        stored.get("corr_id"),
                        api_key_id,
                        stored.get("user_external_id"),
                        _serialize_datetime(created_at),
                        _serialize_datetime(expires_at),
                        _serialize_datetime(min(expires_at, created_at + timedelta(days=1))),
                        stored.get("status"),
                        stored.get("request_mime_type"),
                        stored.get("request_duration_seconds"),
                        stored.get("transcript"),
                        stored.get("reply_text"),
                        1 if stored.get("tts_available") else 0,
                        stored.get("tts_storage_ref"),
                        stored.get("usage_stt_ms"),
                        stored.get("usage_llm_ms"),
                        stored.get("usage_tts_ms"),
                        stored.get("usage_total_ms"),
                        stored.get("provider_stt"),
                        stored.get("provider_llm"),
                        stored.get("provider_tts"),
                        json.dumps(stored.get("usage") or {}, ensure_ascii=False),
                        _serialize_json(stored.get("client_meta")),
                        _serialize_json(stored.get("meta_tags")),
                    ),
                )
            METRICS.inc_mem_write()
            if self._track_session_metrics:
                self._update_sessions_current()
        except sqlite3.Error:
            METRICS.inc_error("/audio")
        return stored

    def get_session(
        self,
        session_id: str,
        api_key_id_autenticada: Optional[str] = None,
    ) -> Optional[AudioSession]:
        if api_key_id_autenticada is None:
            raise AccessDeniedError("api_key_id_autenticada is required")
        row = self._fetch_one(
            "SELECT * FROM audio_sessions WHERE session_id = ? AND api_key_id = ?",
            (session_id, api_key_id_autenticada),
        )
        if row is None:
            return None
        METRICS.inc_mem_read()
        return _row_to_session(row)

    def list_sessions(
        self,
        api_key_id_autenticada: str,
        limit: int = 50,
        offset: int = 0,
    ) -> List[AudioSession]:
        return self.list_by_api_key(
            api_key_id=api_key_id_autenticada,
            limit=limit,
            offset=offset,
            api_key_id_autenticada=api_key_id_autenticada,
        )

    def list_by_user(
        self,
        user_external_id: str,
        limit: int = 50,
        offset: int = 0,
        api_key_id_autenticada: Optional[str] = None,
    ) -> List[AudioSession]:
        if api_key_id_autenticada is None:
            raise AccessDeniedError("api_key_id_autenticada is required")

        if self._purge_enabled:
            self.purge_expired(now=datetime.now(timezone.utc))

        rows = self._fetch_all(
            """
            SELECT * FROM audio_sessions
            WHERE user_external_id = ? AND api_key_id = ?
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (user_external_id, api_key_id_autenticada, limit, offset),
        )
        METRICS.inc_mem_read()
        return [_row_to_session(row) for row in rows]

    def list_by_api_key(
        self,
        api_key_id: str,
        limit: int = 50,
        offset: int = 0,
        api_key_id_autenticada: Optional[str] = None,
    ) -> List[AudioSession]:
        if api_key_id_autenticada is None:
            raise AccessDeniedError("api_key_id_autenticada is required")
        if api_key_id != api_key_id_autenticada:
            raise AccessDeniedError("access denied for api_key_id")

        if self._purge_enabled:
            self.purge_expired(now=datetime.now(timezone.utc))

        rows = self._fetch_all(
            """
            SELECT * FROM audio_sessions
            WHERE api_key_id = ?
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (api_key_id, limit, offset),
        )
        METRICS.inc_mem_read()
        return [_row_to_session(row) for row in rows]

    def purge_expired(self, now: Optional[datetime] = None) -> None:
        if now is None:
            now = datetime.now(timezone.utc)
        now = _as_utc(now)
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "SELECT COUNT(*) FROM audio_sessions WHERE expires_at <= ?",
                    (_serialize_datetime(now),),
                )
                purged = int(cursor.fetchone()[0])
                connection.execute(
                    "DELETE FROM audio_sessions WHERE expires_at <= ?",
                    (_serialize_datetime(now),),
                )
            if purged > 0:
                METRICS.inc_audio_sessions_purged(purged)
            if self._track_session_metrics:
                self._update_sessions_current()
        except sqlite3.Error:
            METRICS.inc_error("/audio")

    def _build_expires_at(self, created_at: datetime) -> datetime:
        expires_at = created_at + timedelta(days=self._retention_days)
        if self._persist_transcript or self._persist_reply_text:
            expires_at = min(expires_at, created_at + timedelta(days=1))
        return expires_at

    def _resolve_api_key_id(self, session: AudioSession) -> str:
        x_api_key = session.get("x_api_key")
        if isinstance(x_api_key, str) and x_api_key:
            return derive_api_key_id(x_api_key)

        api_key_id = str(session.get("api_key_id") or "")
        if _API_KEY_ID_RE.fullmatch(api_key_id):
            return api_key_id

        raise ValueError("api_key_id must be a pre-derived 12-char sha256 id or provide x_api_key")

    def _connect(self) -> sqlite3.Connection:
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._storage_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _fetch_all(self, query: str, params: tuple[object, ...]) -> List[sqlite3.Row]:
        try:
            with self._connect() as connection:
                return connection.execute(query, params).fetchall()
        except sqlite3.Error:
            METRICS.inc_error("/audio")
            return []

    def _fetch_one(self, query: str, params: tuple[object, ...]) -> Optional[sqlite3.Row]:
        try:
            with self._connect() as connection:
                row = connection.execute(query, params).fetchone()
                return cast(Optional[sqlite3.Row], row)
        except sqlite3.Error:
            METRICS.inc_error("/audio")
            return None

    def _update_sessions_current(self) -> None:
        row = self._fetch_one("SELECT COUNT(*) AS total FROM audio_sessions", ())
        total = int(row["total"]) if row is not None else 0
        METRICS.set_audio_sessions_current(total)

    def _backup_if_configured(self) -> None:
        backup_path = get_audio_session_sqlite_backup_path()
        if not backup_path:
            return
        try:
            backup_target = Path(backup_path)
            backup_target.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as source, sqlite3.connect(backup_target) as destination:
                source.backup(destination)
        except (OSError, sqlite3.Error):
            METRICS.inc_error("/audio")

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS audio_sessions (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    corr_id TEXT,
                    api_key_id TEXT NOT NULL,
                    user_external_id TEXT,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    sensitive_expires_at TEXT,
                    status TEXT,
                    request_mime_type TEXT,
                    request_duration_seconds REAL,
                    transcript TEXT,
                    reply_text TEXT,
                    tts_available INTEGER,
                    tts_storage_ref TEXT,
                    usage_stt_ms INTEGER,
                    usage_llm_ms INTEGER,
                    usage_tts_ms INTEGER,
                    usage_total_ms INTEGER,
                    provider_stt TEXT,
                    provider_llm TEXT,
                    provider_tts TEXT,
                    usage_json TEXT,
                    client_meta_json TEXT,
                    meta_tags_json TEXT
                )
                """
            )
            connection.execute(
                (
                    "CREATE INDEX IF NOT EXISTS idx_audio_sessions_session_id "
                    "ON audio_sessions(session_id)"
                )
            )
            connection.execute(
                (
                    "CREATE INDEX IF NOT EXISTS idx_audio_sessions_expires "
                    "ON audio_sessions(expires_at)"
                )
            )
            connection.execute(
                (
                    "CREATE INDEX IF NOT EXISTS idx_audio_sessions_api_key "
                    "ON audio_sessions(api_key_id)"
                )
            )
            connection.execute(
                (
                    "CREATE INDEX IF NOT EXISTS idx_audio_sessions_user "
                    "ON audio_sessions(user_external_id)"
                )
            )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _serialize_json(payload: Optional[Dict[str, str]]) -> Optional[str]:
    if payload is None:
        return None
    return json.dumps(payload, ensure_ascii=False)


def _serialize_datetime(value: datetime) -> str:
    return _as_utc(value).isoformat()


def _row_to_session(row: sqlite3.Row) -> AudioSession:
    return cast(
        AudioSession,
        {
            "id": row["id"],
            "session_id": row["session_id"],
            "corr_id": row["corr_id"],
            "api_key_id": row["api_key_id"],
            "user_external_id": row["user_external_id"],
            "created_at": _parse_datetime(row["created_at"]),
            "expires_at": _parse_datetime(row["expires_at"]),
            "status": row["status"],
            "request_mime_type": row["request_mime_type"],
            "request_duration_seconds": row["request_duration_seconds"],
            "transcript": row["transcript"],
            "reply_text": row["reply_text"],
            "tts_available": bool(row["tts_available"]),
            "tts_storage_ref": row["tts_storage_ref"],
            "usage_stt_ms": row["usage_stt_ms"],
            "usage_llm_ms": row["usage_llm_ms"],
            "usage_tts_ms": row["usage_tts_ms"],
            "usage_total_ms": row["usage_total_ms"],
            "provider_stt": row["provider_stt"],
            "provider_llm": row["provider_llm"],
            "provider_tts": row["provider_tts"],
            "usage": _parse_json(row["usage_json"], default={}),
            "client_meta": _parse_json(row["client_meta_json"], default=None),
            "meta_tags": _parse_json(row["meta_tags_json"], default=None),
        },
    )


def _parse_datetime(value: Optional[str]) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    try:
        return _as_utc(datetime.fromisoformat(value))
    except ValueError:
        return datetime.now(timezone.utc)


def _parse_json(
    value: Optional[str],
    default: Optional[Dict[str, object]],
) -> Optional[Dict[str, object]]:
    if value is None:
        return default
    try:
        return cast(Optional[Dict[str, object]], json.loads(value))
    except json.JSONDecodeError:
        return default


__all__ = ["SqliteAudioSessionRepository"]
