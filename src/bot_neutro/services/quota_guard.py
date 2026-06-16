from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from .quota_policy_store import QuotaPolicy, QuotaPolicyStore
from .usage_ledger import UsageLedger


class Decision(str, Enum):
    ALLOW = "allow"
    WARN = "warn"
    FALLBACK = "fallback"
    SOFT_STOP = "soft_stop"
    HARD_BLOCK = "hard_block"


@dataclass(frozen=True)
class QuotaDecisionResult:
    decision: Decision
    pct_before: float
    pct_after: float
    used_units: float
    projected_units: float
    policy: QuotaPolicy | None


def _period_window_utc(now_utc: datetime, period: str) -> tuple[datetime, datetime]:
    safe_now = now_utc.astimezone(timezone.utc)
    if period != "monthly":
        return safe_now, safe_now
    start = safe_now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if start.month == 12:
        end = start.replace(year=start.year + 1, month=1)
    else:
        end = start.replace(month=start.month + 1)
    return start, end


def evaluate_quota(
    vendor: str,
    stage: str,
    units_type: str,
    projected_units: float,
    ledger: UsageLedger,
    policy_store: QuotaPolicyStore,
    now_utc: datetime,
) -> QuotaDecisionResult:
    period = "monthly"
    policy = policy_store.get_policy(vendor, stage, units_type, period=period)
    if policy is None or not policy.active or policy.free_limit_units <= 0:
        return QuotaDecisionResult(
            decision=Decision.ALLOW,
            pct_before=0.0,
            pct_after=0.0,
            used_units=0.0,
            projected_units=projected_units,
            policy=policy,
        )

    period_start_utc, period_end_utc = _period_window_utc(now_utc, policy.period)
    used = ledger.get_usage(vendor, stage, period_start_utc, period_end_utc, units_type)

    pct_before = used / policy.free_limit_units
    pct_after = (used + projected_units) / policy.free_limit_units

    if pct_after >= policy.hard_threshold_pct:
        decision = Decision.HARD_BLOCK
    elif pct_after >= policy.soft_threshold_pct:
        decision = Decision.FALLBACK if policy.soft_action == "fallback" else Decision.SOFT_STOP
    elif pct_after >= policy.warn_threshold_pct:
        decision = Decision.WARN
    else:
        decision = Decision.ALLOW

    return QuotaDecisionResult(
        decision=decision,
        pct_before=pct_before,
        pct_after=pct_after,
        used_units=used,
        projected_units=projected_units,
        policy=policy,
    )


__all__ = ["Decision", "QuotaDecisionResult", "evaluate_quota"]
