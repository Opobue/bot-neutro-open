from __future__ import annotations

import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Optional

from .metrics_runtime import METRICS, InMemoryMetrics

PLAN_RANK = {"Free": 0, "Pro": 1, "Enterprise": 2}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlanRegistryRecord:
    api_key_id: str
    tenant_id: str
    plan_name: str
    status: str
    effective_from: datetime
    updated_at: datetime


@dataclass(frozen=True)
class AuditLogEntry:
    entry_id: int
    timestamp: datetime
    actor: str
    api_key_id: str
    action: str
    plan_before: str | None
    plan_after: str | None
    reason: str
    correlation_id: str | None


class PlanRegistry:
    def __init__(
        self,
        metrics: InMemoryMetrics | None = None,
        storage_path: Optional[str] = None,
        cache_ttl_seconds: int = 30,
    ) -> None:
        self._metrics = metrics or METRICS
        storage_value = (
            storage_path
            or os.getenv("PLAN_REGISTRY_SQLITE_PATH")
            or "/tmp/bot_neutro_plan_registry.sqlite"
        )
        self._storage_path = Path(storage_value)
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self._storage_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = Lock()
        self._cache: dict[str, tuple[float, PlanRegistryRecord]] = {}
        self._cache_ttl_seconds = max(cache_ttl_seconds, 0)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    api_key_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    plan_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    effective_from TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    api_key_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    plan_before TEXT,
                    plan_after TEXT,
                    reason TEXT NOT NULL,
                    correlation_id TEXT
                )
                """
            )

    def get_plan_assignment(self, api_key_id: str) -> Optional[PlanRegistryRecord]:
        now = time.time()
        with self._lock:
            cached = self._cache.get(api_key_id)
            if cached and now - cached[0] <= self._cache_ttl_seconds:
                self._metrics.inc_api_key_registry_read()
                return cached[1]

            try:
                cursor = self._connection.execute(
                    "SELECT * FROM api_keys WHERE api_key_id = ?",
                    (api_key_id,),
                )
                row = cursor.fetchone()
            except sqlite3.Error:
                logger.exception(
                    "plan_registry_read_failed",
                    extra={"api_key_id": api_key_id},
                )
                return None
            finally:
                self._metrics.inc_api_key_registry_read()

            if row is None:
                return None

            record = PlanRegistryRecord(
                api_key_id=row["api_key_id"],
                tenant_id=row["tenant_id"],
                plan_name=row["plan_name"],
                status=row["status"],
                effective_from=_parse_timestamp(row["effective_from"]),
                updated_at=_parse_timestamp(row["updated_at"]),
            )
            self._cache[api_key_id] = (now, record)
            return record

    def set_plan_assignment(
        self,
        api_key_id: str,
        plan_name: str,
        effective_from: datetime | None,
        actor: str,
        reason: str,
        correlation_id: str | None = None,
    ) -> None:
        effective = effective_from or datetime.utcnow()
        now = datetime.utcnow()

        with self._lock:
            existing = self._fetch_record(api_key_id)
            plan_before = existing.plan_name if existing else None
            status = existing.status if existing else "active"
            tenant_id = existing.tenant_id if existing else api_key_id

            try:
                with self._connection:
                    self._connection.execute(
                        """
                        INSERT INTO api_keys (
                            api_key_id,
                            tenant_id,
                            plan_name,
                            status,
                            effective_from,
                            updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(api_key_id) DO UPDATE SET
                            tenant_id=excluded.tenant_id,
                            plan_name=excluded.plan_name,
                            status=excluded.status,
                            effective_from=excluded.effective_from,
                            updated_at=excluded.updated_at
                        """,
                        (
                            api_key_id,
                            tenant_id,
                            plan_name,
                            status,
                            _serialize_timestamp(effective),
                            _serialize_timestamp(now),
                        ),
                    )
                    action = _plan_change_action(plan_before, plan_name, existing)
                    self._append_audit_log(
                        api_key_id=api_key_id,
                        actor=actor,
                        action=action,
                        plan_before=plan_before,
                        plan_after=plan_name,
                        reason=reason,
                        correlation_id=correlation_id,
                        timestamp=now,
                    )
            except sqlite3.Error:
                logger.exception(
                    "plan_registry_write_failed",
                    extra={"api_key_id": api_key_id},
                )
                return
            finally:
                self._metrics.inc_api_key_registry_write()

            record = PlanRegistryRecord(
                api_key_id=api_key_id,
                tenant_id=tenant_id,
                plan_name=plan_name,
                status=status,
                effective_from=effective,
                updated_at=now,
            )
            self._cache[api_key_id] = (time.time(), record)

    def upgrade_plan(
        self,
        api_key_id: str,
        plan_name: str,
        actor: str,
        reason: str,
        correlation_id: str | None = None,
        effective_from: datetime | None = None,
    ) -> None:
        self.set_plan_assignment(
            api_key_id=api_key_id,
            plan_name=plan_name,
            effective_from=effective_from,
            actor=actor,
            reason=reason,
            correlation_id=correlation_id,
        )

    def downgrade_plan(
        self,
        api_key_id: str,
        plan_name: str,
        actor: str,
        reason: str,
        correlation_id: str | None = None,
        effective_from: datetime | None = None,
    ) -> None:
        self.set_plan_assignment(
            api_key_id=api_key_id,
            plan_name=plan_name,
            effective_from=effective_from,
            actor=actor,
            reason=reason,
            correlation_id=correlation_id,
        )

    def suspend_key(
        self,
        api_key_id: str,
        actor: str,
        reason: str,
        correlation_id: str | None = None,
    ) -> None:
        self.set_status(
            api_key_id=api_key_id,
            status="suspended",
            actor=actor,
            reason=reason,
            correlation_id=correlation_id,
        )

    def reactivate_key(
        self,
        api_key_id: str,
        actor: str,
        reason: str,
        correlation_id: str | None = None,
    ) -> None:
        self.set_status(
            api_key_id=api_key_id,
            status="active",
            actor=actor,
            reason=reason,
            correlation_id=correlation_id,
        )

    def set_status(
        self,
        api_key_id: str,
        status: str,
        actor: str,
        reason: str,
        correlation_id: str | None = None,
    ) -> None:
        normalized_status = status.lower()
        now = datetime.utcnow()

        with self._lock:
            existing = self._fetch_record(api_key_id)
            plan_name = existing.plan_name if existing else "Free"
            tenant_id = existing.tenant_id if existing else api_key_id
            previous_status = existing.status if existing else None

            try:
                with self._connection:
                    self._connection.execute(
                        """
                        INSERT INTO api_keys (
                            api_key_id,
                            tenant_id,
                            plan_name,
                            status,
                            effective_from,
                            updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(api_key_id) DO UPDATE SET
                            tenant_id=excluded.tenant_id,
                            plan_name=excluded.plan_name,
                            status=excluded.status,
                            updated_at=excluded.updated_at
                        """,
                        (
                            api_key_id,
                            tenant_id,
                            plan_name,
                            normalized_status,
                            _serialize_timestamp(existing.effective_from if existing else now),
                            _serialize_timestamp(now),
                        ),
                    )
                    action = _status_change_action(previous_status, normalized_status)
                    self._append_audit_log(
                        api_key_id=api_key_id,
                        actor=actor,
                        action=action,
                        plan_before=plan_name,
                        plan_after=plan_name,
                        reason=reason,
                        correlation_id=correlation_id,
                        timestamp=now,
                    )
            except sqlite3.Error:
                logger.exception(
                    "plan_registry_status_failed",
                    extra={"api_key_id": api_key_id},
                )
                return
            finally:
                self._metrics.inc_api_key_registry_write()

            record = PlanRegistryRecord(
                api_key_id=api_key_id,
                tenant_id=tenant_id,
                plan_name=plan_name,
                status=normalized_status,
                effective_from=existing.effective_from if existing else now,
                updated_at=now,
            )
            self._cache[api_key_id] = (time.time(), record)

    def list_audit_log(
        self,
        api_key_id: str | None = None,
        limit: int = 50,
    ) -> list[AuditLogEntry]:
        query = "SELECT * FROM audit_log"
        params: list[object] = []
        if api_key_id:
            query += " WHERE api_key_id = ?"
            params.append(api_key_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(max(limit, 1))
        try:
            cursor = self._connection.execute(query, params)
            rows = cursor.fetchall()
        except sqlite3.Error:
            logger.exception(
                "plan_registry_audit_read_failed",
                extra={"api_key_id": api_key_id},
            )
            return []
        return [
            AuditLogEntry(
                entry_id=row["id"],
                timestamp=_parse_timestamp(row["timestamp"]),
                actor=row["actor"],
                api_key_id=row["api_key_id"],
                action=row["action"],
                plan_before=row["plan_before"],
                plan_after=row["plan_after"],
                reason=row["reason"],
                correlation_id=row["correlation_id"],
            )
            for row in rows
        ]

    def _fetch_record(self, api_key_id: str) -> Optional[PlanRegistryRecord]:
        try:
            cursor = self._connection.execute(
                "SELECT * FROM api_keys WHERE api_key_id = ?",
                (api_key_id,),
            )
            row = cursor.fetchone()
        except sqlite3.Error:
            logger.exception(
                "plan_registry_fetch_failed",
                extra={"api_key_id": api_key_id},
            )
            return None
        if row is None:
            return None
        return PlanRegistryRecord(
            api_key_id=row["api_key_id"],
            tenant_id=row["tenant_id"],
            plan_name=row["plan_name"],
            status=row["status"],
            effective_from=_parse_timestamp(row["effective_from"]),
            updated_at=_parse_timestamp(row["updated_at"]),
        )

    def _append_audit_log(
        self,
        api_key_id: str,
        actor: str,
        action: str,
        plan_before: str | None,
        plan_after: str | None,
        reason: str,
        correlation_id: str | None,
        timestamp: datetime,
    ) -> None:
        try:
            self._connection.execute(
                """
                INSERT INTO audit_log (
                    timestamp,
                    actor,
                    api_key_id,
                    action,
                    plan_before,
                    plan_after,
                    reason,
                    correlation_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _serialize_timestamp(timestamp),
                    actor,
                    api_key_id,
                    action,
                    plan_before,
                    plan_after,
                    reason,
                    correlation_id,
                ),
            )
            self._metrics.inc_audit_log_append()
        except sqlite3.Error:
            logger.exception(
                "plan_registry_audit_append_failed",
                extra={"api_key_id": api_key_id},
            )


def _plan_change_action(
    plan_before: str | None,
    plan_after: str,
    existing: PlanRegistryRecord | None,
) -> str:
    if existing is None:
        return "create_key"
    if plan_before == plan_after:
        return "plan_refresh"
    before_rank = PLAN_RANK.get(plan_before or "")
    after_rank = PLAN_RANK.get(plan_after)
    if before_rank is not None and after_rank is not None:
        return "upgrade" if after_rank > before_rank else "downgrade"
    return "change_plan"


def _status_change_action(previous_status: str | None, new_status: str) -> str:
    if new_status == "suspended" and previous_status != "suspended":
        return "suspend"
    if new_status == "active" and previous_status == "suspended":
        return "reactivate"
    return "status_change"


def _serialize_timestamp(value: datetime) -> str:
    return value.replace(microsecond=0).isoformat() + "Z"


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", ""))


def get_default_plan_registry(metrics: InMemoryMetrics | None = None) -> PlanRegistry:
    cache_ttl = int(os.getenv("PLAN_REGISTRY_CACHE_TTL_SECONDS", "30"))
    return PlanRegistry(metrics=metrics or METRICS, cache_ttl_seconds=cache_ttl)


__all__ = [
    "AuditLogEntry",
    "PlanRegistry",
    "PlanRegistryRecord",
    "get_default_plan_registry",
]
