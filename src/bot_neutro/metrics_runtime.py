from threading import Lock
from typing import Any, Dict, List


class InMemoryMetrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self._requests_total: Dict[str, int] = {}
        self._errors_total: Dict[str, int] = {"/audio": 0, "/metrics": 0}
        self._llm_tier_denied_total: Dict[tuple[str, str, str], int] = {}
        self._api_key_limit_exceeded_total: Dict[tuple[str, str], int] = {}
        self._api_key_limit_active: Dict[str, int] = {}
        self._api_key_limit_retry_after_bounds: List[float] = [
            60,
            300,
            900,
            3600,
            21600,
            86400,
            float("inf"),
        ]
        self._api_key_limit_retry_after_buckets: Dict[tuple[str, str], Dict[float, int]] = {}
        self._api_key_limit_retry_after_count: Dict[tuple[str, str], int] = {}
        self._api_key_limit_retry_after_sum: Dict[tuple[str, str], float] = {}
        self._api_key_plan_requests_total: Dict[tuple[str, str], float] = {}
        self._api_key_plan_audio_minutes_total: Dict[tuple[str, str], float] = {}
        self._billing_events_total: Dict[tuple[str, str], int] = {}
        self._billing_errors_total: Dict[str, int] = {}
        self._api_key_registry_reads_total: int = 0
        self._api_key_registry_writes_total: int = 0
        self._audit_log_appends_total: int = 0
        self._rate_limit_hits_total: int = 0
        self._mem_reads_total: int = 0
        self._mem_writes_total: int = 0
        self._interaction_persist_total: Dict[tuple[str, str], int] = {}
        self._stub_ask_persist_total: Dict[str, int] = {"ok": 0, "error": 0}
        self._audio_sessions_purged_total: int = 0
        self._audio_sessions_current: int = 0
        self._llm_requests_total: Dict[str, int] = {}
        self._llm_errors_total: Dict[str, int] = {}
        self._supabase_errors_total: Dict[str, int] = {}
        self._whatsapp_send_errors_total: Dict[str, int] = {}
        self._llm_latency_bucket_bounds: List[float] = [50, 150, 300, 800, 2000, float("inf")]
        self._llm_latency_buckets: Dict[str, Dict[float, int]] = {}
        self._llm_latency_count: Dict[str, int] = {}
        self._llm_latency_sum: Dict[str, float] = {}

        self._latency_bucket_bounds: List[float] = [0.1, 0.5, 1.0, float("inf")]
        self._latency_buckets: Dict[str, Dict[float, int]] = {}
        self._latency_count: Dict[str, int] = {}
        self._latency_sum: Dict[str, float] = {}
        self._ensure_latency_route("/healthz")
        self._ensure_latency_route("/audio")

    def _ensure_latency_route(self, route: str) -> None:
        if route not in self._latency_buckets:
            self._latency_buckets[route] = {bound: 0 for bound in self._latency_bucket_bounds}
            self._latency_count[route] = 0
            self._latency_sum[route] = 0.0

    def inc_request(self, route: str) -> None:
        with self._lock:
            self._requests_total[route] = self._requests_total.get(route, 0) + 1

    def inc_error(self, route: str) -> None:
        with self._lock:
            self._errors_total[route] = self._errors_total.get(route, 0) + 1

    def inc_llm_tier_denied_total(
        self, route: str, requested_tier: str | None, authorized_tier: str
    ) -> None:
        with self._lock:
            key = (route, requested_tier or "none", authorized_tier)
            self._llm_tier_denied_total[key] = self._llm_tier_denied_total.get(key, 0) + 1

    def inc_api_key_limit_exceeded(self, plan: str, reason: str) -> None:
        with self._lock:
            key = (plan, reason)
            self._api_key_limit_exceeded_total[key] = (
                self._api_key_limit_exceeded_total.get(key, 0) + 1
            )

    def set_api_key_limit_active(self, plan: str, count: int) -> None:
        with self._lock:
            self._api_key_limit_active[plan] = count

    def observe_api_key_limit_retry_after(self, plan: str, reason: str, seconds: int) -> None:
        with self._lock:
            key = (plan, reason)
            if key not in self._api_key_limit_retry_after_buckets:
                self._api_key_limit_retry_after_buckets[key] = {
                    bound: 0 for bound in self._api_key_limit_retry_after_bounds
                }
                self._api_key_limit_retry_after_count[key] = 0
                self._api_key_limit_retry_after_sum[key] = 0.0

            self._api_key_limit_retry_after_count[key] += 1
            self._api_key_limit_retry_after_sum[key] += seconds

            for bound in self._api_key_limit_retry_after_bounds:
                if seconds <= bound:
                    self._api_key_limit_retry_after_buckets[key][bound] += 1

    def inc_api_key_plan_requests(self, plan: str, tier: str, count: float) -> None:
        with self._lock:
            key = (plan, tier)
            self._api_key_plan_requests_total[key] = (
                self._api_key_plan_requests_total.get(key, 0.0) + count
            )

    def inc_api_key_plan_audio_minutes(self, plan: str, tier: str, minutes: float) -> None:
        with self._lock:
            key = (plan, tier)
            self._api_key_plan_audio_minutes_total[key] = (
                self._api_key_plan_audio_minutes_total.get(key, 0.0) + minutes
            )

    def inc_billing_event(self, event_type: str, plan: str) -> None:
        with self._lock:
            key = (event_type, plan)
            self._billing_events_total[key] = self._billing_events_total.get(key, 0) + 1

    def inc_billing_error(self, stage: str) -> None:
        with self._lock:
            self._billing_errors_total[stage] = self._billing_errors_total.get(stage, 0) + 1

    def inc_api_key_registry_read(self) -> None:
        with self._lock:
            self._api_key_registry_reads_total += 1

    def inc_api_key_registry_write(self) -> None:
        with self._lock:
            self._api_key_registry_writes_total += 1

    def inc_audit_log_append(self) -> None:
        with self._lock:
            self._audit_log_appends_total += 1

    def inc_rate_limit_hit(self) -> None:
        with self._lock:
            self._rate_limit_hits_total += 1

    def inc_mem_read(self) -> None:
        with self._lock:
            self._mem_reads_total += 1

    def inc_mem_write(self) -> None:
        with self._lock:
            self._mem_writes_total += 1

    def inc_stub_ask_persist(self, status: str) -> None:
        if status not in ("ok", "error"):
            raise ValueError("status must be either 'ok' or 'error'.")
        with self._lock:
            self._stub_ask_persist_total[status] = self._stub_ask_persist_total.get(status, 0) + 1

    def inc_interaction_persist(self, module: str, status: str) -> None:
        if status not in ("ok", "error"):
            raise ValueError("status must be either 'ok' or 'error'.")
        normalized_module = module.strip() if module.strip() else "unknown"
        with self._lock:
            key = (normalized_module, status)
            self._interaction_persist_total[key] = self._interaction_persist_total.get(key, 0) + 1

    def inc_audio_sessions_purged(self, count: int) -> None:
        with self._lock:
            self._audio_sessions_purged_total += count

    def set_audio_sessions_current(self, count: int) -> None:
        with self._lock:
            self._audio_sessions_current = count

    def observe_latency(self, route: str, duration_seconds: float) -> None:
        with self._lock:
            self._ensure_latency_route(route)
            self._latency_count[route] += 1
            self._latency_sum[route] += duration_seconds

            for bound in self._latency_bucket_bounds:
                if duration_seconds <= bound:
                    self._latency_buckets[route][bound] += 1

    def _ensure_llm_provider(self, provider: str) -> None:
        if provider not in self._llm_latency_buckets:
            self._llm_latency_buckets[provider] = {
                bound: 0 for bound in self._llm_latency_bucket_bounds
            }
            self._llm_latency_count[provider] = 0
            self._llm_latency_sum[provider] = 0.0

    def inc_llm_requests_total(self, provider: str) -> None:
        with self._lock:
            self._llm_requests_total[provider] = self._llm_requests_total.get(provider, 0) + 1

    def inc_llm_errors_total(self, provider: str) -> None:
        with self._lock:
            self._llm_errors_total[provider] = self._llm_errors_total.get(provider, 0) + 1

    def observe_llm_latency_ms(self, provider: str, latency_ms: float) -> None:
        with self._lock:
            self._ensure_llm_provider(provider)
            self._llm_latency_count[provider] += 1
            self._llm_latency_sum[provider] += latency_ms
            for bound in self._llm_latency_bucket_bounds:
                if latency_ms <= bound:
                    self._llm_latency_buckets[provider][bound] += 1

    def inc_supabase_error(self, operation: str) -> None:
        """Incrementa el contador de errores de Supabase por operación."""
        with self._lock:
            self._supabase_errors_total[operation] = (
                self._supabase_errors_total.get(operation, 0) + 1
            )

    def inc_whatsapp_send_error(self, direction: str) -> None:
        """Incrementa el contador de errores de envío WhatsApp.

        direction: 'outbound' para mensajes al cliente/repartidor.
        """
        with self._lock:
            self._whatsapp_send_errors_total[direction] = (
                self._whatsapp_send_errors_total.get(direction, 0) + 1
            )

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            requests_total = dict(self._requests_total)
            errors_total = dict(self._errors_total)
            for route in ("/audio", "/metrics"):
                errors_total.setdefault(route, 0)

            latency_snapshot: Dict[str, Dict[str, Dict[float, int] | float | int]] = {}
            for route, buckets in self._latency_buckets.items():
                latency_snapshot[route] = {
                    "buckets": dict(buckets),
                    "count": self._latency_count.get(route, 0),
                    "sum": self._latency_sum.get(route, 0.0),
                }

            llm_tier_denied_snapshot = [
                {
                    "route": route,
                    "requested_tier": requested_tier,
                    "authorized_tier": authorized_tier,
                    "value": value,
                }
                for (
                    route,
                    requested_tier,
                    authorized_tier,
                ), value in self._llm_tier_denied_total.items()
            ]

            api_key_limit_exceeded_snapshot = [
                {
                    "plan": plan,
                    "reason": reason,
                    "value": value,
                }
                for (plan, reason), value in self._api_key_limit_exceeded_total.items()
            ]

            api_key_limit_retry_after_snapshot = [
                {
                    "plan": plan,
                    "reason": reason,
                    "buckets": dict(
                        self._api_key_limit_retry_after_buckets.get((plan, reason), {})
                    ),
                    "count": self._api_key_limit_retry_after_count.get((plan, reason), 0),
                    "sum": self._api_key_limit_retry_after_sum.get((plan, reason), 0.0),
                }
                for (plan, reason) in self._api_key_limit_retry_after_buckets.keys()
            ]

            api_key_plan_requests_snapshot = [
                {"plan": plan, "tier": tier, "value": value}
                for (plan, tier), value in self._api_key_plan_requests_total.items()
            ]

            api_key_plan_audio_minutes_snapshot = [
                {"plan": plan, "tier": tier, "value": value}
                for (plan, tier), value in self._api_key_plan_audio_minutes_total.items()
            ]

            billing_events_snapshot = [
                {"event_type": event_type, "plan": plan, "value": value}
                for (event_type, plan), value in self._billing_events_total.items()
            ]

            billing_errors_snapshot = [
                {"stage": stage, "value": value}
                for stage, value in self._billing_errors_total.items()
            ]

            llm_latency_snapshot = [
                {
                    "provider": provider,
                    "buckets": dict(buckets),
                    "count": self._llm_latency_count.get(provider, 0),
                    "sum": self._llm_latency_sum.get(provider, 0.0),
                }
                for provider, buckets in self._llm_latency_buckets.items()
            ]

            return {
                "requests_total": requests_total,
                "errors_total": errors_total,
                "llm_tier_denied_total": llm_tier_denied_snapshot,
                "api_key_limit_exceeded_total": api_key_limit_exceeded_snapshot,
                "api_key_limit_active": dict(self._api_key_limit_active),
                "api_key_limit_retry_after": api_key_limit_retry_after_snapshot,
                "api_key_limit_retry_after_bounds": list(self._api_key_limit_retry_after_bounds),
                "api_key_plan_requests_total": api_key_plan_requests_snapshot,
                "api_key_plan_audio_minutes_total": api_key_plan_audio_minutes_snapshot,
                "billing_events_total": billing_events_snapshot,
                "billing_errors_total": billing_errors_snapshot,
                "api_key_registry_reads_total": self._api_key_registry_reads_total,
                "api_key_registry_writes_total": self._api_key_registry_writes_total,
                "audit_log_appends_total": self._audit_log_appends_total,
                "rate_limit_hits_total": self._rate_limit_hits_total,
                "mem_reads_total": self._mem_reads_total,
                "mem_writes_total": self._mem_writes_total,
                "interaction_persist_total": [
                    {"module": module, "status": status, "value": value}
                    for (module, status), value in self._interaction_persist_total.items()
                ],
                "stub_ask_persist_total": dict(self._stub_ask_persist_total),
                "audio_sessions_purged_total": self._audio_sessions_purged_total,
                "audio_sessions_current": self._audio_sessions_current,
                "llm_requests_total": dict(self._llm_requests_total),
                "llm_errors_total": dict(self._llm_errors_total),
                "supabase_errors_total": dict(self._supabase_errors_total),
                "whatsapp_send_errors_total": dict(self._whatsapp_send_errors_total),
                "llm_latency_ms": llm_latency_snapshot,
                "llm_latency_ms_bucket_bounds": list(self._llm_latency_bucket_bounds),
                "latency": latency_snapshot,
                "latency_bucket_bounds": list(self._latency_bucket_bounds),
            }


METRICS = InMemoryMetrics()


__all__ = ["InMemoryMetrics", "METRICS"]
