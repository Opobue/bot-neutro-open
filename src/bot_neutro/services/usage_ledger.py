from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional, Protocol


@dataclass
class UsageEntry:
    correlation_id: str
    route: str
    env: str
    stage: str
    vendor: str
    provider_id: str
    units_type: str
    units: float
    success: bool = True
    outcome_detail: Optional[str] = None
    api_key_id: Optional[str] = None
    user_id: Optional[str] = None
    meta: Optional[dict[str, Any]] = None


class UsageLedger(Protocol):
    def record(self, entry: UsageEntry) -> None: ...

    def get_usage(
        self,
        vendor: str,
        stage: str,
        period_start_utc: datetime,
        period_end_utc: datetime,
        units_type: str,
    ) -> float: ...


class NoopUsageLedger:
    def record(self, entry: UsageEntry) -> None:
        return

    def get_usage(
        self,
        vendor: str,
        stage: str,
        period_start_utc: datetime,
        period_end_utc: datetime,
        units_type: str,
    ) -> float:
        return 0.0


class SupabaseUsageLedger:
    def __init__(
        self,
        supabase_url: str,
        supabase_key: str,
        table_name: str = "provider_usage_ledger",
    ) -> None:
        if importlib.util.find_spec("supabase") is None:
            raise RuntimeError("Missing optional dependency 'supabase'.")
        if not supabase_url or not supabase_key:
            raise ValueError("SUPABASE_URL and SUPABASE_KEY are required.")

        supabase_module = importlib.import_module("supabase")
        create_client = supabase_module.create_client

        self._table_name = table_name
        self._client = create_client(supabase_url, supabase_key)

    def record(self, entry: UsageEntry) -> None:
        payload = {
            "correlation_id": entry.correlation_id,
            "route": entry.route,
            "env": entry.env,
            "api_key_id": entry.api_key_id,
            "user_id": entry.user_id,
            "stage": entry.stage,
            "vendor": entry.vendor,
            "provider_id": entry.provider_id,
            "units_type": entry.units_type,
            "units": entry.units,
            "success": entry.success,
            "outcome_detail": entry.outcome_detail,
            "meta": entry.meta,
        }
        self._client.table(self._table_name).insert(payload).execute()

    def get_usage(
        self,
        vendor: str,
        stage: str,
        period_start_utc: datetime,
        period_end_utc: datetime,
        units_type: str,
    ) -> float:
        response = (
            self._client.table(self._table_name)
            .select("units")
            .eq("vendor", vendor)
            .eq("stage", stage)
            .eq("units_type", units_type)
            .gte("ts_utc", period_start_utc.isoformat())
            .lt("ts_utc", period_end_utc.isoformat())
            .execute()
        )
        rows = response.data if isinstance(response.data, list) else []
        total_units = 0.0
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            units_value = row.get("units", 0.0)
            if isinstance(units_value, (int, float)):
                total_units += float(units_value)
            elif isinstance(units_value, str):
                try:
                    total_units += float(units_value)
                except ValueError:
                    continue
        return total_units


def get_usage_ledger() -> UsageLedger:
    if os.getenv("USAGE_LEDGER_ENABLED", "0") != "1":
        return NoopUsageLedger()

    backend = os.getenv("USAGE_LEDGER_BACKEND", "noop").strip().lower()
    if backend != "supabase":
        return NoopUsageLedger()

    return SupabaseUsageLedger(
        supabase_url=os.getenv("SUPABASE_URL", ""),
        supabase_key=os.getenv("SUPABASE_KEY", ""),
    )


__all__ = [
    "UsageEntry",
    "UsageLedger",
    "NoopUsageLedger",
    "SupabaseUsageLedger",
    "get_usage_ledger",
]
