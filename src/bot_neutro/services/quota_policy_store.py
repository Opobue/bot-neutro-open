from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Protocol


@dataclass(frozen=True)
class QuotaPolicy:
    vendor: str
    stage: str
    units_type: str
    period: str = "monthly"
    free_limit_units: float = 0.0
    warn_threshold_pct: float = 0.85
    soft_threshold_pct: float = 0.95
    hard_threshold_pct: float = 0.98
    soft_action: str = "fallback"
    hard_action: str = "hard_block"
    fallback_vendor: str | None = None
    fallback_provider_id: str | None = None
    active: bool = True


class QuotaPolicyStore(Protocol):
    def get_policy(
        self, vendor: str, stage: str, units_type: str, period: str = "monthly"
    ) -> QuotaPolicy | None: ...


class InMemoryQuotaPolicyStore:
    def __init__(self, policies: list[QuotaPolicy] | None = None) -> None:
        self._policies: Dict[tuple[str, str, str, str], QuotaPolicy] = {}
        for policy in policies or []:
            self._policies[(policy.vendor, policy.stage, policy.units_type, policy.period)] = policy

    def get_policy(
        self, vendor: str, stage: str, units_type: str, period: str = "monthly"
    ) -> QuotaPolicy | None:
        return self._policies.get((vendor, stage, units_type, period))


class SupabaseQuotaPolicyStore:
    def get_policy(
        self, vendor: str, stage: str, units_type: str, period: str = "monthly"
    ) -> QuotaPolicy | None:
        # TODO(kaizen-l2): add Supabase-backed policy retrieval when QUOTA_POLICY_SOURCE=supabase.
        return None


def policy_store_from_env_json(raw_json: str) -> InMemoryQuotaPolicyStore:
    if not raw_json.strip():
        return InMemoryQuotaPolicyStore([])

    payload = json.loads(raw_json)
    if not isinstance(payload, list):
        raise ValueError("QUOTA_POLICY_JSON must be a JSON list")

    policies: list[QuotaPolicy] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        policy = QuotaPolicy(
            vendor=str(item["vendor"]),
            stage=str(item["stage"]),
            units_type=str(item["units_type"]),
            period=str(item.get("period", "monthly")),
            free_limit_units=float(item["free_limit_units"]),
            warn_threshold_pct=float(item.get("warn_threshold_pct", 0.85)),
            soft_threshold_pct=float(item.get("soft_threshold_pct", 0.95)),
            hard_threshold_pct=float(item.get("hard_threshold_pct", 0.98)),
            soft_action=str(item.get("soft_action", "fallback")),
            hard_action=str(item.get("hard_action", "hard_block")),
            fallback_vendor=item.get("fallback_vendor"),
            fallback_provider_id=item.get("fallback_provider_id"),
            active=bool(item.get("active", True)),
        )
        policies.append(policy)
    return InMemoryQuotaPolicyStore(policies)


def get_quota_policy_store() -> QuotaPolicyStore:
    if os.getenv("QUOTA_POLICY_SOURCE", "env_json").strip().lower() != "env_json":
        return SupabaseQuotaPolicyStore()
    return policy_store_from_env_json(os.getenv("QUOTA_POLICY_JSON", "[]"))


__all__ = [
    "QuotaPolicy",
    "QuotaPolicyStore",
    "InMemoryQuotaPolicyStore",
    "SupabaseQuotaPolicyStore",
    "get_quota_policy_store",
]
