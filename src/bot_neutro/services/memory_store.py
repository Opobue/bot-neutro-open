from __future__ import annotations

import os

from memory import ProgressMemoryStore, StubMemoryStore


def _use_supabase() -> bool:
    return os.getenv("USE_SUPABASE", "0") == "1"


def get_memory_store() -> StubMemoryStore | ProgressMemoryStore:
    if _use_supabase():
        supabase_url = os.getenv("SUPABASE_URL", "")
        supabase_key = os.getenv("SUPABASE_KEY", "")
        return ProgressMemoryStore(supabase_url, supabase_key)
    return StubMemoryStore()
