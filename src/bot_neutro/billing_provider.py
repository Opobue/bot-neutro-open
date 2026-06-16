from __future__ import annotations

import json
import logging
import os
import urllib.request
import urllib.response
from dataclasses import dataclass
from typing import Any, Protocol, cast

from .metrics_runtime import METRICS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InvoiceSummary:
    period_start: str
    period_end: str
    total_events: int
    currency: str = "USD"


class BillingProvider(Protocol):
    def record_usage(
        self,
        api_key_id: str,
        plan_name: str,
        tier: str,
        usage: dict[str, Any],
        corr_id: str | None = None,
    ) -> None:
        ...

    def invoice_period_close(self, period_start: str, period_end: str) -> InvoiceSummary:
        ...


class StubBillingProvider:
    def record_usage(
        self,
        api_key_id: str,
        plan_name: str,
        tier: str,
        usage: dict[str, Any],
        corr_id: str | None = None,
    ) -> None:
        METRICS.inc_billing_event("record_usage", plan_name)
        return None

    def invoice_period_close(self, period_start: str, period_end: str) -> InvoiceSummary:
        METRICS.inc_billing_event("invoice_period_close", "all")
        return InvoiceSummary(period_start=period_start, period_end=period_end, total_events=0)


def get_default_billing_provider() -> BillingProvider:
    provider = os.getenv("BILLING_PROVIDER", "stub").lower()
    if provider == "real":
        return RealBillingProvider()
    return StubBillingProvider()


class RealBillingProvider:
    """Billing provider real que envía eventos a un backend externo.

    La implementación usa HTTP POST con payload JSON y es controlada vía:
    - BILLING_ENDPOINT (default: https://billing.example.com/usage)
    - BILLING_API_KEY (opcional)
    """

    def __init__(self) -> None:
        self._endpoint = os.getenv("BILLING_ENDPOINT", "https://billing.example.com/usage")
        self._api_key = os.getenv("BILLING_API_KEY", "")
        self._timeout = 5.0

    def record_usage(
        self,
        api_key_id: str,
        plan_name: str,
        tier: str,
        usage: dict[str, Any],
        corr_id: str | None = None,
    ) -> None:
        payload = {
            "event_type": "record_usage",
            "api_key_id": api_key_id,
            "plan": plan_name,
            "tier": tier,
            "usage": usage,
            "corr_id": corr_id,
        }
        try:
            self._post_json(self._endpoint, payload)
            METRICS.inc_billing_event("record_usage", plan_name)
        except Exception:
            METRICS.inc_billing_error("record_usage")
            logger.exception(
                "billing_record_usage_failed",
                extra={
                    "api_key_id": api_key_id,
                    "plan_name": plan_name,
                    "tier": tier,
                    "corr_id": corr_id,
                    "endpoint": self._endpoint,
                },
            )

    def invoice_period_close(self, period_start: str, period_end: str) -> InvoiceSummary:
        payload = {
            "event_type": "invoice_period_close",
            "period_start": period_start,
            "period_end": period_end,
        }
        endpoint = self._endpoint.rstrip("/") + "/close"
        try:
            response = self._post_json(endpoint, payload)
            data = json.loads(response or "{}")
            summary = InvoiceSummary(
                period_start=period_start,
                period_end=period_end,
                total_events=int(data.get("total_events", 0)),
                currency=data.get("currency", "USD"),
            )
            METRICS.inc_billing_event("invoice_period_close", "all")
            return summary
        except Exception:
            METRICS.inc_billing_error("invoice_period_close")
            logger.exception(
                "billing_invoice_period_close_failed",
                extra={"period_start": period_start, "period_end": period_end},
            )
            return InvoiceSummary(period_start=period_start, period_end=period_end, total_events=0)

    def _post_json(self, url: str, payload: dict[str, Any]) -> str:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self._timeout) as resp:
            response = cast(urllib.response.addinfourl, resp)
            raw = response.read()
            text: Any = raw.decode("utf-8")
            return cast(str, text)


__all__ = [
    "BillingProvider",
    "InvoiceSummary",
    "RealBillingProvider",
    "StubBillingProvider",
    "get_default_billing_provider",
]
