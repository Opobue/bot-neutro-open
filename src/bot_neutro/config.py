from __future__ import annotations

import os

DEFAULT_AUDIO_STORAGE_PROVIDER = "file"
DEFAULT_AUDIO_SESSION_SQLITE_PATH = "/tmp/bot_neutro_audio_sessions.sqlite"


def get_audio_storage_provider() -> str:
    return os.getenv("AUDIO_STORAGE_PROVIDER", DEFAULT_AUDIO_STORAGE_PROVIDER).lower()


def get_audio_session_sqlite_path() -> str:
    return os.getenv("AUDIO_SESSION_SQLITE_PATH", DEFAULT_AUDIO_SESSION_SQLITE_PATH)


def get_audio_session_sqlite_backup_path() -> str:
    return os.getenv("AUDIO_SESSION_SQLITE_BACKUP_PATH", "")
