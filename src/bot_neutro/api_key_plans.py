from __future__ import annotations

import os
import time
from dataclasses import dataclass
from threading import Lock
from typing import Dict, Iterable, Optional

from .llm_tiers import TIER_FREEMIUM, TIER_PREMIUM
from .metrics_runtime import InMemoryMetrics
from .plan_registry import PlanRegistry
from .security_ids import derive_api_key_id

HOUR_SECONDS = 60 * 60
DAY_SECONDS = 24 * 60 * 60
MONTH_SECONDS = 30 * DAY_SECONDS
MB_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ApiKeyPlan:
    name: str
    authorized_tier: str
    allowed_tiers: frozenset[str]
    requests_per_hour: int
    requests_per_day: int
    requests_per_month: int
    audio_minutes_per_month: float
    max_duration_seconds: int
    max_file_bytes: int
    max_channels: int
    premium_multiplier: float


@dataclass(frozen=True)
class ApiKeyPlanAssignment:
    api_key_id: str
    plan: ApiKeyPlan

    @property
    def plan_name(self) -> str:
        return self.plan.name

    @property
    def authorized_tier(self) -> str:
        return self.plan.authorized_tier

    @property
    def allowed_tiers(self) -> frozenset[str]:
        return self.plan.allowed_tiers


@dataclass
class _UsageWindow:
    window_start: float
    count: float


@dataclass
class ApiKeyUsageState:
    requests_hour: _UsageWindow
    requests_day: _UsageWindow
    requests_month: _UsageWindow
    audio_minutes_month: _UsageWindow
    last_seen: float


@dataclass(frozen=True)
class PlanLimitResult:
    allowed: bool
    reason: Optional[str] = None
    retry_after_seconds: int = 0


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value


def _plan_overrides(plan: str, default: ApiKeyPlan) -> ApiKeyPlan:
    plan_prefix = plan.upper()

    requests_per_hour = _parse_int_env(
        f"API_KEY_PLAN_{plan_prefix}_REQUESTS_PER_HOUR", default.requests_per_hour
    )
    requests_per_day = _parse_int_env(
        f"API_KEY_PLAN_{plan_prefix}_REQUESTS_PER_DAY", default.requests_per_day
    )
    requests_per_month = _parse_int_env(
        f"API_KEY_PLAN_{plan_prefix}_REQUESTS_PER_MONTH", default.requests_per_month
    )
    audio_minutes_per_month = _parse_float_env(
        f"API_KEY_PLAN_{plan_prefix}_AUDIO_MINUTES_PER_MONTH",
        default.audio_minutes_per_month,
    )
    max_duration_seconds = _parse_int_env(
        f"API_KEY_PLAN_{plan_prefix}_MAX_DURATION_SECONDS", default.max_duration_seconds
    )
    max_file_mb = _parse_float_env(
        f"API_KEY_PLAN_{plan_prefix}_MAX_FILE_MB", default.max_file_bytes / MB_BYTES
    )
    max_channels = _parse_int_env(f"API_KEY_PLAN_{plan_prefix}_MAX_CHANNELS", default.max_channels)
    premium_multiplier = _parse_float_env(
        f"API_KEY_PLAN_{plan_prefix}_PREMIUM_MULTIPLIER", default.premium_multiplier
    )

    return ApiKeyPlan(
        name=default.name,
        authorized_tier=default.authorized_tier,
        allowed_tiers=default.allowed_tiers,
        requests_per_hour=requests_per_hour,
        requests_per_day=requests_per_day,
        requests_per_month=requests_per_month,
        audio_minutes_per_month=audio_minutes_per_month,
        max_duration_seconds=max_duration_seconds,
        max_file_bytes=int(max_file_mb * MB_BYTES),
        max_channels=max_channels,
        premium_multiplier=premium_multiplier,
    )


def build_plan_catalog() -> Dict[str, ApiKeyPlan]:
    base_catalog = {
        "Free": ApiKeyPlan(
            name="Free",
            authorized_tier=TIER_FREEMIUM,
            allowed_tiers=frozenset({TIER_FREEMIUM}),
            requests_per_hour=120,
            requests_per_day=1000,
            requests_per_month=20000,
            audio_minutes_per_month=300.0,
            max_duration_seconds=180,
            max_file_bytes=10 * MB_BYTES,
            max_channels=1,
            premium_multiplier=1.0,
        ),
        "Pro": ApiKeyPlan(
            name="Pro",
            authorized_tier=TIER_PREMIUM,
            allowed_tiers=frozenset({TIER_FREEMIUM, TIER_PREMIUM}),
            requests_per_hour=1000,
            requests_per_day=10000,
            requests_per_month=200000,
            audio_minutes_per_month=3000.0,
            max_duration_seconds=600,
            max_file_bytes=50 * MB_BYTES,
            max_channels=2,
            premium_multiplier=2.0,
        ),
        "Enterprise": ApiKeyPlan(
            name="Enterprise",
            authorized_tier=TIER_PREMIUM,
            allowed_tiers=frozenset({TIER_FREEMIUM, TIER_PREMIUM}),
            requests_per_hour=6000,
            requests_per_day=60000,
            requests_per_month=1_000_000,
            audio_minutes_per_month=30000.0,
            max_duration_seconds=1200,
            max_file_bytes=200 * MB_BYTES,
            max_channels=2,
            premium_multiplier=1.5,
        ),
    }

    return {name: _plan_overrides(name, plan) for name, plan in base_catalog.items()}


def parse_api_key_plans(raw: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for item in raw.split(","):
        chunk = item.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            continue
        api_key, plan = chunk.split(":", 1)
        api_key = api_key.strip()
        plan = plan.strip()
        if api_key and plan:
            mapping[derive_api_key_id(api_key)] = plan
    return mapping


class ApiKeyPlanProvider:
    def __init__(
        self,
        metrics: InMemoryMetrics,
        assignments: Optional[Dict[str, str]] = None,
        plan_catalog: Optional[Dict[str, ApiKeyPlan]] = None,
        plan_registry: Optional[PlanRegistry] = None,
    ) -> None:
        self._metrics = metrics
        self._env_assignments = assignments or parse_api_key_plans(
            os.getenv("API_KEY_PLANS", "")
        )
        self._plan_catalog = plan_catalog or build_plan_catalog()
        self._plan_registry = plan_registry
        self._usage: Dict[str, ApiKeyUsageState] = {}
        self._lock = Lock()
        self._resolved_assignments: Dict[str, str] = {}
        self._usage_ttl_seconds = _parse_int_env("API_KEY_USAGE_TTL_SECONDS", 24 * 3600)
        self._max_tracked_keys = _parse_int_env("API_KEY_USAGE_MAX_KEYS", 10000)
        self._usage_prune_interval_seconds = max(
            0.0, _parse_float_env("API_KEY_USAGE_PRUNE_INTERVAL_SECONDS", 5.0)
        )
        self._last_prune_at = 0.0

    def list_plan_names(self) -> Iterable[str]:
        return self._plan_catalog.keys()

    def get_assignment(self, api_key: str) -> Optional[ApiKeyPlanAssignment]:
        api_key_id = derive_api_key_id(api_key)
        plan_name = None
        if self._plan_registry is not None:
            record = self._plan_registry.get_plan_assignment(api_key_id)
            if record is not None:
                if record.status.lower() == "suspended":
                    return None
                plan_name = record.plan_name
        if not plan_name:
            plan_name = self._env_assignments.get(api_key_id)
        if not plan_name:
            if self._plan_catalog.get("Free") is None:
                return None
            plan_name = "Free"
            self._env_assignments[api_key_id] = plan_name
        plan = self._plan_catalog.get(plan_name)
        if plan is None:
            return None
        self._resolved_assignments[api_key_id] = plan_name
        return ApiKeyPlanAssignment(api_key_id=api_key_id, plan=plan)

    def _ensure_state(self, api_key_id: str, now: float) -> ApiKeyUsageState:
        state = self._usage.get(api_key_id)
        if state is None:
            state = ApiKeyUsageState(
                requests_hour=_UsageWindow(window_start=now, count=0.0),
                requests_day=_UsageWindow(window_start=now, count=0.0),
                requests_month=_UsageWindow(window_start=now, count=0.0),
                audio_minutes_month=_UsageWindow(window_start=now, count=0.0),
                last_seen=now,
            )
            self._usage[api_key_id] = state
        state.last_seen = now
        self._maybe_prune_usage(now)
        return state

    def _maybe_prune_usage(self, now: float) -> None:
        if self._max_tracked_keys > 0 and len(self._usage) > self._max_tracked_keys:
            self._prune_usage(now)
            self._last_prune_at = now
            return

        if self._usage_prune_interval_seconds <= 0:
            self._prune_usage(now)
            self._last_prune_at = now
            return

        if now - self._last_prune_at >= self._usage_prune_interval_seconds:
            self._prune_usage(now)
            self._last_prune_at = now

    def _prune_usage(self, now: float) -> None:
        if self._usage_ttl_seconds > 0:
            expired = [
                api_key_id
                for api_key_id, state in self._usage.items()
                if now - state.last_seen > self._usage_ttl_seconds
            ]
            for api_key_id in expired:
                self._usage.pop(api_key_id, None)
                self._resolved_assignments.pop(api_key_id, None)

        if self._max_tracked_keys > 0 and len(self._usage) > self._max_tracked_keys:
            sorted_keys = sorted(
                self._usage.items(),
                key=lambda item: item[1].last_seen,
            )
            overflow = len(self._usage) - self._max_tracked_keys
            for api_key_id, _state in sorted_keys[:overflow]:
                self._usage.pop(api_key_id, None)
                self._resolved_assignments.pop(api_key_id, None)

    def _refresh_window(self, window: _UsageWindow, window_seconds: int, now: float) -> None:
        if now - window.window_start >= window_seconds:
            window.window_start = now
            window.count = 0.0

    def _window_retry_after(self, window: _UsageWindow, window_seconds: int, now: float) -> int:
        return max(0, int(window_seconds - (now - window.window_start)))

    def get_quota_remaining(self, assignment: ApiKeyPlanAssignment) -> Dict[str, float]:
        plan = assignment.plan
        now = time.time()
        with self._lock:
            state = self._ensure_state(assignment.api_key_id, now)
            self._refresh_window(state.requests_hour, HOUR_SECONDS, now)
            self._refresh_window(state.requests_day, DAY_SECONDS, now)
            self._refresh_window(state.requests_month, MONTH_SECONDS, now)
            self._refresh_window(state.audio_minutes_month, MONTH_SECONDS, now)

            return {
                "requests_per_hour": max(0.0, plan.requests_per_hour - state.requests_hour.count),
                "requests_per_day": max(0.0, plan.requests_per_day - state.requests_day.count),
                "requests_per_month": max(
                    0.0, plan.requests_per_month - state.requests_month.count
                ),
                "audio_minutes_per_month": max(
                    0.0, plan.audio_minutes_per_month - state.audio_minutes_month.count
                ),
            }

    def check_and_consume(
        self,
        assignment: ApiKeyPlanAssignment,
        tier: str,
        audio_size_bytes: int,
        duration_seconds: Optional[float],
        channels: int,
    ) -> PlanLimitResult:
        plan = assignment.plan
        if audio_size_bytes > plan.max_file_bytes:
            return PlanLimitResult(allowed=False, reason="max_file_bytes", retry_after_seconds=0)
        if duration_seconds is not None and duration_seconds > plan.max_duration_seconds:
            return PlanLimitResult(
                allowed=False, reason="max_duration_seconds", retry_after_seconds=0
            )
        if channels > plan.max_channels:
            return PlanLimitResult(allowed=False, reason="max_channels", retry_after_seconds=0)

        multiplier = plan.premium_multiplier if tier == TIER_PREMIUM else 1.0
        audio_minutes = 0.0
        if duration_seconds is not None:
            audio_minutes = (duration_seconds / 60.0) * multiplier

        now = time.time()
        with self._lock:
            state = self._ensure_state(assignment.api_key_id, now)
            self._refresh_window(state.requests_hour, HOUR_SECONDS, now)
            self._refresh_window(state.requests_day, DAY_SECONDS, now)
            self._refresh_window(state.requests_month, MONTH_SECONDS, now)
            self._refresh_window(state.audio_minutes_month, MONTH_SECONDS, now)

            if state.requests_hour.count + multiplier > plan.requests_per_hour:
                retry_after = self._window_retry_after(state.requests_hour, HOUR_SECONDS, now)
                return PlanLimitResult(
                    allowed=False, reason="requests_per_hour", retry_after_seconds=retry_after
                )
            if state.requests_day.count + multiplier > plan.requests_per_day:
                retry_after = self._window_retry_after(state.requests_day, DAY_SECONDS, now)
                return PlanLimitResult(
                    allowed=False, reason="requests_per_day", retry_after_seconds=retry_after
                )
            if state.requests_month.count + multiplier > plan.requests_per_month:
                retry_after = self._window_retry_after(state.requests_month, MONTH_SECONDS, now)
                return PlanLimitResult(
                    allowed=False,
                    reason="requests_per_month",
                    retry_after_seconds=retry_after,
                )
            if (
                audio_minutes
                and state.audio_minutes_month.count + audio_minutes > plan.audio_minutes_per_month
            ):
                retry_after = self._window_retry_after(
                    state.audio_minutes_month, MONTH_SECONDS, now
                )
                return PlanLimitResult(
                    allowed=False,
                    reason="audio_minutes_per_month",
                    retry_after_seconds=retry_after,
                )

            state.requests_hour.count += multiplier
            state.requests_day.count += multiplier
            state.requests_month.count += multiplier
            state.audio_minutes_month.count += audio_minutes

        self._metrics.inc_api_key_plan_requests(plan.name, tier, multiplier)
        if audio_minutes:
            self._metrics.inc_api_key_plan_audio_minutes(plan.name, tier, audio_minutes)

        return PlanLimitResult(allowed=True)

    def record_limit_exceeded(
        self, plan: ApiKeyPlan, reason: str, retry_after_seconds: int
    ) -> None:
        self._metrics.inc_api_key_limit_exceeded(plan.name, reason)
        if retry_after_seconds:
            self._metrics.observe_api_key_limit_retry_after(plan.name, reason, retry_after_seconds)
        self._refresh_active_limits(plan)

    def _refresh_active_limits(self, plan: ApiKeyPlan) -> None:
        now = time.time()
        count = 0
        with self._lock:
            self._maybe_prune_usage(now)
            for api_key_id, state in self._usage.items():
                assignment_plan = self._resolved_assignments.get(api_key_id)
                if assignment_plan != plan.name:
                    continue
                self._refresh_window(state.requests_hour, HOUR_SECONDS, now)
                self._refresh_window(state.requests_day, DAY_SECONDS, now)
                self._refresh_window(state.requests_month, MONTH_SECONDS, now)
                self._refresh_window(state.audio_minutes_month, MONTH_SECONDS, now)
                if (
                    state.requests_hour.count >= plan.requests_per_hour
                    or state.requests_day.count >= plan.requests_per_day
                    or state.requests_month.count >= plan.requests_per_month
                    or state.audio_minutes_month.count >= plan.audio_minutes_per_month
                ):
                    count += 1
        self._metrics.set_api_key_limit_active(plan.name, count)


__all__ = [
    "ApiKeyPlan",
    "ApiKeyPlanAssignment",
    "ApiKeyPlanProvider",
    "PlanLimitResult",
    "build_plan_catalog",
    "parse_api_key_plans",
]
