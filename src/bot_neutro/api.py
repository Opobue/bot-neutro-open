import logging
import os
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, cast
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

from alma.ledger.runtime import InMemoryLedger
from alma.runtime import handle_alma_request
from stub.api import router as stub_router

from . import __version__
from .api_key_plans import ApiKeyPlanProvider
from .audio_pipeline import AudioPipeline, AudioRequestContext, AudioResponseContext, PipelineError
from .audio_storage import get_default_audio_session_repository
from .billing_provider import BillingProvider, get_default_billing_provider
from .llm_tiers import (
    TierInvalidError,
    effective_tier,
    normalize_requested_tier,
)
from .metrics_runtime import METRICS
from .middleware import (
    CorrelationIdMiddleware,
    JSONLoggingMiddleware,
    RateLimitMiddleware,
    RequestLatencyMiddleware,
)
from .plan_registry import get_default_plan_registry
from .providers.factory import build_llm_provider, build_stt_provider, build_tts_provider
from .security_ids import derive_api_key_id
from .services.memory_store import get_memory_store
from .services.quota_policy_store import get_quota_policy_store
from .services.usage_ledger import get_usage_ledger

METRICS_PAYLOAD = """# HELP sensei_request_latency_seconds Request latency
# TYPE sensei_request_latency_seconds histogram
# HELP sensei_rate_limit_hits_total Total requests rejected by rate limit
# TYPE sensei_rate_limit_hits_total counter
# HELP errors_total Total errors seen by route
# TYPE errors_total counter
# HELP llm_tier_denied_total Total denied LLM tier requests
# TYPE llm_tier_denied_total counter
# HELP api_key_limit_exceeded_total Total API key plan limits exceeded
# TYPE api_key_limit_exceeded_total counter
# HELP api_key_limit_active Active API key limits
# TYPE api_key_limit_active gauge
# HELP api_key_limit_retry_after_seconds Retry-after seconds for API key plan limits
# TYPE api_key_limit_retry_after_seconds histogram
# HELP api_key_plan_requests_total Total requests by plan and tier
# TYPE api_key_plan_requests_total counter
# HELP api_key_plan_audio_minutes_total Total audio minutes by plan and tier
# TYPE api_key_plan_audio_minutes_total counter
# HELP billing_events_total Total billing events
# TYPE billing_events_total counter
# HELP billing_errors_total Total billing errors
# TYPE billing_errors_total counter
# HELP api_key_registry_reads_total Total registry reads
# TYPE api_key_registry_reads_total counter
# HELP api_key_registry_writes_total Total registry writes
# TYPE api_key_registry_writes_total counter
# HELP audit_log_appends_total Total audit log appends
# TYPE audit_log_appends_total counter
# HELP mem_reads_total Memory reads
# TYPE mem_reads_total counter
# HELP mem_writes_total Memory writes
# TYPE mem_writes_total counter
# HELP interaction_persist_total Total interaction persistence attempts by module and status
# TYPE interaction_persist_total counter
# HELP stub_ask_persist_total Total /stub/ask persistence attempts by status
# TYPE stub_ask_persist_total counter
# HELP audio_sessions_purged_total Audio sessions purged from storage
# TYPE audio_sessions_purged_total counter
# HELP audio_sessions_current Current audio sessions stored
# TYPE audio_sessions_current gauge
# HELP llm_requests_total Total LLM requests by provider
# TYPE llm_requests_total counter
# HELP llm_errors_total Total LLM errors by provider
# TYPE llm_errors_total counter
# HELP llm_latency_ms LLM latency in milliseconds by provider
# TYPE llm_latency_ms histogram
# HELP sensei_requests_total Total requests by route
# TYPE sensei_requests_total counter
"""


def _load_env_if_present() -> None:
    dotenv_path = Path(".env")
    if dotenv_path.is_file():
        load_dotenv(dotenv_path, override=False)


_load_env_if_present()


def _parse_stats_max_sessions() -> int:
    raw = os.getenv("AUDIO_STATS_MAX_SESSIONS", "20000")
    try:
        value = int(raw)
    except ValueError:
        return 20000
    if value < 0:
        return 0
    return value


STATS_MAX_SESSIONS = _parse_stats_max_sessions()


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("MUNAY_CORS_ORIGINS", "")
    if not raw:
        return ["http://localhost:5173", "http://127.0.0.1:5173"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


CORS_ORIGINS = _parse_cors_origins()


def _with_outcome(response: Response, outcome: str = "ok", detail: str | None = None) -> None:
    response.headers.setdefault("X-Outcome", outcome)
    if outcome == "error" and detail is not None:
        response.headers["X-Outcome-Detail"] = detail
        return
    if "X-Outcome-Detail" in response.headers:
        del response.headers["X-Outcome-Detail"]


def _parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _resolve_input_seconds(duration_seconds: float | None, audio_bytes: bytes) -> float:
    if duration_seconds is not None and duration_seconds > 0:
        return float(duration_seconds)
    estimated_by_size = len(audio_bytes) / 16000.0
    return max(3.0, estimated_by_size)


def _get_request_corr_id(request: Request) -> str:
    state_corr_id = getattr(request.state, "correlation_id", None)
    if isinstance(state_corr_id, str) and state_corr_id:
        return state_corr_id
    return request.headers.get("X-Correlation-Id") or str(uuid4())


logger = logging.getLogger(__name__)


class AlmaRouteRequest(BaseModel):
    user_id: str | None = None
    message: str | None = None
    space_id: str | None = None
    corr_id: str | None = None


def create_app() -> FastAPI:
    app = FastAPI(title="bot-neutro", version=__version__)
    app.state.alma_ledger = InMemoryLedger()
    app.state.audio_session_repo = get_default_audio_session_repository()
    app.state.memory_store = get_memory_store()
    app.state.audio_pipeline = AudioPipeline(
        session_repo=app.state.audio_session_repo,
        stt_provider=build_stt_provider(),
        tts_provider=build_tts_provider(),
        llm_provider=build_llm_provider(),
        memory_store=app.state.memory_store,
        usage_ledger=get_usage_ledger(),
        quota_policy_store=get_quota_policy_store(),
    )
    app.state.plan_registry = get_default_plan_registry(METRICS)
    app.state.api_key_plan_provider = ApiKeyPlanProvider(
        METRICS,
        plan_registry=app.state.plan_registry,
    )
    app.state.billing_provider = get_default_billing_provider()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(RequestLatencyMiddleware)
    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(JSONLoggingMiddleware)
    app.include_router(stub_router)

    @app.middleware("http")
    async def set_default_outcome(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        if request.url.path.startswith("/alma"):
            return response
        response.headers.setdefault("X-Outcome", "ok")
        return response

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> Response:
        corr_id = _get_request_corr_id(request)
        logger.exception("Unhandled exception", exc_info=exc, extra={"corr_id": corr_id})
        if request.url.path.startswith("/alma"):
            return JSONResponse(
                {"detail": "Internal Server Error"},
                status_code=500,
                headers={
                    "X-Correlation-Id": corr_id,
                    "X-Outcome": "ERROR",
                    "X-Outcome-Detail": "runtime.internal_error",
                },
            )
        detail_value = "audio.internal_error" if request.url.path == "/audio" else "internal_error"
        response = JSONResponse({"detail": "Internal Server Error"}, status_code=500)
        _with_outcome(response, outcome="error", detail=detail_value)
        response.headers["X-Correlation-Id"] = corr_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> Response:
        corr_id = _get_request_corr_id(request)
        if request.url.path.startswith("/alma"):
            return JSONResponse(
                {"detail": exc.errors()},
                status_code=400,
                headers={
                    "X-Correlation-Id": corr_id,
                    "X-Outcome": "ERROR",
                    "X-Outcome-Detail": "validation.bad_request",
                },
            )
        is_audio = request.url.path == "/audio"
        response = JSONResponse({"detail": exc.errors()}, status_code=400 if is_audio else 422)
        detail_value = "audio.bad_request" if is_audio else "validation_error"
        _with_outcome(response, outcome="error", detail=detail_value)
        response.headers["X-Correlation-Id"] = corr_id
        return response

    @app.get("/healthz")
    async def healthcheck(request: Request) -> JSONResponse:
        METRICS.inc_request("/healthz")
        response = JSONResponse({"status": "ok"})
        _with_outcome(response)
        return response

    @app.get("/readyz")
    async def readiness(request: Request) -> JSONResponse:
        METRICS.inc_request("/readyz")
        response = JSONResponse({"status": "ok"})
        _with_outcome(response)
        return response

    @app.get("/version")
    async def version(request: Request) -> JSONResponse:
        METRICS.inc_request("/version")
        response = JSONResponse({"version": __version__})
        _with_outcome(response)
        return response

    @app.post("/alma/route")
    async def alma_route(request: Request, payload: AlmaRouteRequest) -> JSONResponse:
        METRICS.inc_request("/alma/route")
        payload_data = payload.model_dump(exclude_none=True)
        corr_id = request.headers.get("X-Correlation-Id")
        if corr_id:
            payload_data["corr_id"] = corr_id

        response = handle_alma_request(payload_data, ledger=request.app.state.alma_ledger)
        return JSONResponse(response.body, status_code=200, headers=response.headers)

    @app.get("/metrics")
    async def metrics(request: Request) -> PlainTextResponse:
        METRICS.inc_request("/metrics")
        snapshot = METRICS.snapshot()
        dynamic_lines = []

        for route, latency in snapshot["latency"].items():
            for bound in snapshot["latency_bucket_bounds"]:
                bound_label = "+Inf" if bound == float("inf") else str(bound)
                value = latency["buckets"].get(bound, 0)
                dynamic_lines.append(
                    f'sensei_request_latency_seconds_bucket{{route="{route}",'
                    f'le="{bound_label}"}} {value}'
                )
            dynamic_lines.append(
                f'sensei_request_latency_seconds_count{{route="{route}"}} {latency["count"]}'
            )
            dynamic_lines.append(
                f'sensei_request_latency_seconds_sum{{route="{route}"}} {latency["sum"]}'
            )

        dynamic_lines.append(f"sensei_rate_limit_hits_total {snapshot['rate_limit_hits_total']}")
        dynamic_lines.append(f"mem_reads_total {snapshot['mem_reads_total']}")
        dynamic_lines.append(f"mem_writes_total {snapshot['mem_writes_total']}")
        for item in snapshot.get("interaction_persist_total", []):
            dynamic_lines.append(
                "interaction_persist_total"
                f'{{module="{item["module"]}",status="{item["status"]}"}} {item["value"]}'
            )
        for status, value in snapshot.get("stub_ask_persist_total", {}).items():
            dynamic_lines.append(f'stub_ask_persist_total{{status="{status}"}} {value}')
        dynamic_lines.append(
            f"audio_sessions_purged_total {snapshot['audio_sessions_purged_total']}"
        )
        dynamic_lines.append(f"audio_sessions_current {snapshot['audio_sessions_current']}")

        for route, value in snapshot["requests_total"].items():
            dynamic_lines.append(f'sensei_requests_total{{route="{route}"}} {value}')

        for route, value in snapshot["errors_total"].items():
            dynamic_lines.append(f'errors_total{{route="{route}"}} {value}')

        for item in snapshot.get("llm_tier_denied_total", []):
            dynamic_lines.append(
                "llm_tier_denied_total"
                f'{{route="{item["route"]}",requested_tier="{item["requested_tier"]}",'
                f'authorized_tier="{item["authorized_tier"]}"}} {item["value"]}'
            )

        for item in snapshot.get("api_key_limit_exceeded_total", []):
            dynamic_lines.append(
                "api_key_limit_exceeded_total"
                f'{{plan="{item["plan"]}",reason="{item["reason"]}"}} {item["value"]}'
            )

        for plan, value in snapshot.get("api_key_limit_active", {}).items():
            dynamic_lines.append(f'api_key_limit_active{{plan="{plan}"}} {value}')

        for entry in snapshot.get("api_key_limit_retry_after", []):
            for bound in snapshot.get("api_key_limit_retry_after_bounds", []):
                bound_label = "+Inf" if bound == float("inf") else str(bound)
                value = entry["buckets"].get(bound, 0)
                dynamic_lines.append(
                    "api_key_limit_retry_after_seconds_bucket"
                    f'{{plan="{entry["plan"]}",reason="{entry["reason"]}",'
                    f'le="{bound_label}"}} {value}'
                )
            dynamic_lines.append(
                "api_key_limit_retry_after_seconds_count"
                f'{{plan="{entry["plan"]}",reason="{entry["reason"]}"}} {entry["count"]}'
            )
            dynamic_lines.append(
                "api_key_limit_retry_after_seconds_sum"
                f'{{plan="{entry["plan"]}",reason="{entry["reason"]}"}} {entry["sum"]}'
            )

        for item in snapshot.get("api_key_plan_requests_total", []):
            dynamic_lines.append(
                "api_key_plan_requests_total"
                f'{{plan="{item["plan"]}",tier="{item["tier"]}"}} {item["value"]}'
            )

        for item in snapshot.get("api_key_plan_audio_minutes_total", []):
            dynamic_lines.append(
                "api_key_plan_audio_minutes_total"
                f'{{plan="{item["plan"]}",tier="{item["tier"]}"}} {item["value"]}'
            )

        for item in snapshot.get("billing_events_total", []):
            dynamic_lines.append(
                "billing_events_total"
                f'{{event_type="{item["event_type"]}",plan="{item["plan"]}"}} {item["value"]}'
            )

        for item in snapshot.get("billing_errors_total", []):
            dynamic_lines.append(
                "billing_errors_total"
                f'{{stage="{item["stage"]}"}} {item["value"]}'
            )

        dynamic_lines.append(
            f"api_key_registry_reads_total {snapshot.get('api_key_registry_reads_total', 0)}"
        )
        dynamic_lines.append(
            f"api_key_registry_writes_total {snapshot.get('api_key_registry_writes_total', 0)}"
        )
        dynamic_lines.append(
            f"audit_log_appends_total {snapshot.get('audit_log_appends_total', 0)}"
        )

        for provider, value in snapshot.get("llm_requests_total", {}).items():
            dynamic_lines.append(f'llm_requests_total{{provider="{provider}"}} {value}')

        for provider, value in snapshot.get("llm_errors_total", {}).items():
            dynamic_lines.append(f'llm_errors_total{{provider="{provider}"}} {value}')

        for entry in snapshot.get("llm_latency_ms", []):
            for bound in snapshot.get("llm_latency_ms_bucket_bounds", []):
                bound_label = "+Inf" if bound == float("inf") else str(bound)
                value = entry["buckets"].get(bound, 0)
                provider = entry["provider"]
                dynamic_lines.append(
                    f'llm_latency_ms_bucket{{provider="{provider}",le="{bound_label}"}} {value}'
                )
            provider = entry["provider"]
            dynamic_lines.append(f'llm_latency_ms_count{{provider="{provider}"}} {entry["count"]}')
            dynamic_lines.append(f'llm_latency_ms_sum{{provider="{provider}"}} {entry["sum"]}')

        payload = METRICS_PAYLOAD + "\n".join(dynamic_lines)
        response = PlainTextResponse(
            payload,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )
        _with_outcome(response)
        return response

    @app.get("/audio/stats")
    async def audio_stats(
        request: Request, x_api_key: Optional[str] = Header(None, alias="X-API-Key")
    ) -> JSONResponse:
        """
        Stats agregados por tenant. NO expone sesiones ni PII.
        Cumple CONTRATO_NEUTRO_AUDIO_STATS_V1 + POLITICA_PRIVACIDAD_SESIONES.
        """

        corr_id = request.headers.get("X-Correlation-Id") or str(uuid4())
        if not x_api_key:
            response = JSONResponse({"detail": "X-API-Key required"}, status_code=401)
            _with_outcome(response, outcome="error", detail="auth.missing_api_key")
            response.headers.setdefault("X-Correlation-Id", corr_id)
            return response

        METRICS.inc_request("/audio/stats")

        api_key_id = derive_api_key_id(x_api_key)
        sessions = request.app.state.audio_session_repo.list_by_api_key(
            api_key_id,
            limit=STATS_MAX_SESSIONS,
            offset=0,
            api_key_id_autenticada=api_key_id,
        )

        by_stt: Dict[str, int] = {}
        by_llm: Dict[str, int] = {}
        by_tts: Dict[str, int] = {}
        for session in sessions:
            by_stt[session["provider_stt"]] = by_stt.get(session["provider_stt"], 0) + 1
            by_llm[session["provider_llm"]] = by_llm.get(session["provider_llm"], 0) + 1
            by_tts[session["provider_tts"]] = by_tts.get(session["provider_tts"], 0) + 1

        snapshot = METRICS.snapshot()
        payload = {
            "api_key_id": api_key_id,
            "totals": {
                "sessions_current": len(sessions),
                "limit_applied": STATS_MAX_SESSIONS,
                "sessions_purged_total": snapshot.get("audio_sessions_purged_total", 0),
            },
            "by_provider": {
                "stt": by_stt,
                "llm": by_llm,
                "tts": by_tts,
            },
        }

        response = JSONResponse(payload)
        _with_outcome(response)
        response.headers.setdefault("X-Correlation-Id", corr_id)
        return response

    ERROR_STATUS_MAPPING = {
        "bad_request": (400, "audio.bad_request"),
        "unsupported_media_type": (415, "audio.unsupported_media_type"),
        "unauthorized": (401, "auth.unauthorized"),
        "stt_error": (502, "audio.stt_error"),
        "llm_error": (502, "audio.llm_error"),
        "tts_error": (502, "audio.tts_error"),
        "provider_timeout": (504, "audio.provider_timeout"),
        "quota_soft_stop": (429, "quota.soft_stop"),
        "quota_hard_block": (429, "quota.hard_block"),
        "storage_error": (503, "audio.storage_error"),
        "internal_error": (500, "audio.internal_error"),
    }

    VALID_MUNAY_CONTEXTS = {"diario_emocional", "coach_habitos", "reflexion_general"}

    @app.post("/audio")
    async def audio_endpoint(
        request: Request,
        background_tasks: BackgroundTasks,
        audio_file: UploadFile = File(..., description="Audio en formato soportado"),
        locale: str = Form("es-CO"),
        user_external_id: Optional[str] = Form(None),
        x_munay_llm_tier: Optional[str] = Header(default=None, alias="x-munay-llm-tier"),
    ) -> Response:
        METRICS.inc_request("/audio")

        corr_id = _get_request_corr_id(request)
        x_api_key = request.headers.get("X-API-Key")
        if not x_api_key:
            METRICS.inc_error("/audio")
            response = JSONResponse({"detail": "X-API-Key required"}, status_code=401)
            _with_outcome(response, outcome="error", detail="auth.unauthorized")
            response.headers.setdefault("X-Correlation-Id", corr_id)
            return response

        plan_provider: ApiKeyPlanProvider = request.app.state.api_key_plan_provider
        assignment = plan_provider.get_assignment(x_api_key)
        if assignment is None:
            METRICS.inc_error("/audio")
            response = JSONResponse(
                {
                    "error": {
                        "code": "api_key.invalid_plan",
                        "message": "API key does not have an active plan",
                    }
                },
                status_code=403,
            )
            _with_outcome(response, outcome="error", detail="api_key.invalid_plan")
            response.headers.setdefault("Retry-After", "0")
            response.headers.setdefault("X-Correlation-Id", corr_id)
            return response
        api_key_id = derive_api_key_id(x_api_key)
        munay_context = request.headers.get("x-munay-context")

        try:
            requested_tier = normalize_requested_tier(x_munay_llm_tier)
        except TierInvalidError:
            METRICS.inc_error("/audio")
            response = JSONResponse({"detail": "llm.tier_invalid"}, status_code=400)
            _with_outcome(response, outcome="error", detail="llm.tier_invalid")
            response.headers.setdefault("X-Correlation-Id", corr_id)
            return response

        if requested_tier and requested_tier not in assignment.allowed_tiers:
            METRICS.inc_error("/audio")
            METRICS.inc_llm_tier_denied_total(
                "/audio",
                requested_tier,
                assignment.authorized_tier,
            )
            logger.info(
                "llm_tier_denied",
                extra={
                    "event": "llm_tier_denied",
                    "requested_tier": requested_tier,
                    "authorized_tier": assignment.authorized_tier,
                    "api_key_id": api_key_id,
                    "corr_id": corr_id,
                },
            )
            plan_provider.record_limit_exceeded(
                assignment.plan, "tier_not_allowed", retry_after_seconds=0
            )
            response = JSONResponse(
                {
                    "error": {
                        "code": "api_key.limit_exceeded",
                        "message": "API key limit exceeded",
                        "limit": "tier_not_allowed",
                        "plan": assignment.plan_name,
                    }
                },
                status_code=429,
            )
            _with_outcome(response, outcome="error", detail="api_key.limit_exceeded")
            response.headers.setdefault("Retry-After", "0")
            response.headers.setdefault("X-Correlation-Id", corr_id)
            return response

        if munay_context and munay_context not in VALID_MUNAY_CONTEXTS:
            METRICS.inc_error("/audio")
            response = JSONResponse({"detail": "invalid x-munay-context"}, status_code=400)
            _with_outcome(response, outcome="error", detail="audio.bad_request")
            response.headers.setdefault("X-Correlation-Id", corr_id)
            return response

        audio_bytes = await audio_file.read()
        if not audio_bytes:
            METRICS.inc_error("/audio")
            response = JSONResponse({"detail": "empty audio"}, status_code=400)
            _with_outcome(response, outcome="error", detail="audio.bad_request")
            response.headers.setdefault("X-Correlation-Id", corr_id)
            return response

        duration_seconds = _parse_optional_float(request.headers.get("x-audio-duration-seconds"))
        channels = _parse_optional_int(request.headers.get("x-audio-channels")) or 1

        mime_type = audio_file.content_type or ""
        client_meta: Dict[str, str] = {}

        munay_user_id = request.headers.get("x-munay-user-id")
        if munay_user_id:
            client_meta["munay_user_id"] = munay_user_id
        if munay_context:
            client_meta["munay_context"] = munay_context

        llm_tier = effective_tier(requested_tier, assignment.authorized_tier)

        plan_limit_result = plan_provider.check_and_consume(
            assignment,
            llm_tier,
            audio_size_bytes=len(audio_bytes),
            duration_seconds=duration_seconds,
            channels=channels,
        )
        if not plan_limit_result.allowed:
            METRICS.inc_error("/audio")
            limit_reason = plan_limit_result.reason or "unknown"
            plan_provider.record_limit_exceeded(
                assignment.plan,
                limit_reason,
                plan_limit_result.retry_after_seconds,
            )
            response = JSONResponse(
                {
                    "error": {
                        "code": "api_key.limit_exceeded",
                        "message": "API key limit exceeded",
                        "limit": limit_reason,
                        "plan": assignment.plan_name,
                    }
                },
                status_code=429,
            )
            _with_outcome(response, outcome="error", detail="api_key.limit_exceeded")
            response.headers.setdefault("Retry-After", str(plan_limit_result.retry_after_seconds))
            response.headers.setdefault("X-Correlation-Id", corr_id)
            return response

        input_seconds = _resolve_input_seconds(duration_seconds, audio_bytes)

        ctx: AudioRequestContext = {
            "corr_id": corr_id,
            "api_key_id": api_key_id,
            "audio_bytes": audio_bytes,
            "mime_type": mime_type,
            "locale": locale,
            "user_external_id": user_external_id,
            "client_meta": client_meta or None,
            "input_seconds": input_seconds,
        }

        ctx["llm_tier"] = llm_tier

        result: AudioResponseContext | PipelineError = await run_in_threadpool(
            request.app.state.audio_pipeline.process,
            ctx,
        )

        if "code" in cast(Dict[str, Any], result):
            err = cast(PipelineError, result)
            status_code, detail_value = ERROR_STATUS_MAPPING.get(
                err["code"], (500, "audio.internal_error")
            )
            METRICS.inc_error("/audio")
            response = JSONResponse({"detail": err.get("message")}, status_code=status_code)
            _with_outcome(response, outcome="error", detail=detail_value)
        else:
            res = cast(AudioResponseContext, result)
            usage_payload: Dict[str, Any] = {
                "input_seconds": res["usage"]["input_seconds"],
                "output_seconds": res["usage"]["output_seconds"],
                "stt_ms": res["usage"]["stt_ms"],
                "llm_ms": res["usage"]["llm_ms"],
                "tts_ms": res["usage"]["tts_ms"],
                "total_ms": res["usage"]["total_ms"],
                "provider_stt": res["usage"]["provider_stt"],
                "provider_llm": res["usage"]["provider_llm"],
                "provider_tts": res["usage"]["provider_tts"],
            }
            body = {
                "session_id": res.get("session_id"),
                "corr_id": corr_id,
                "transcript": res["transcript"],
                "reply_text": res["reply_text"],
                "tts_url": res.get("tts_url"),
                "usage": usage_payload,
                "meta": res.get("meta"),
            }
            response = JSONResponse(body, status_code=200)
            _with_outcome(response, outcome="ok")
            quota_status = (res.get("meta") or {}).get("quota_status")
            if quota_status == "warning":
                response.headers["X-Quota-Status"] = "warning"
            elif quota_status == "fallback":
                response.headers["X-Quota-Status"] = "fallback"
                response.headers["X-Quota-Detail"] = "quota.near_exhausted"

        response.headers.setdefault("X-Correlation-Id", corr_id)
        if response.status_code == 200:
            _dispatch_billing_event(
                background_tasks,
                request.app.state.billing_provider,
                api_key_id,
                assignment.plan_name,
                llm_tier,
                usage_payload,
                corr_id,
            )
        return response

    return app


_APP: FastAPI | None = None


def get_app() -> FastAPI:
    global _APP
    if _APP is None:
        _APP = create_app()
    return _APP


def _dispatch_billing_event(
    background_tasks: BackgroundTasks,
    provider: BillingProvider,
    api_key_id: str,
    plan_name: str,
    tier: str,
    usage: dict[str, Any],
    corr_id: str | None,
) -> None:
    try:
        background_tasks.add_task(
            provider.record_usage,
            api_key_id,
            plan_name,
            tier,
            usage,
            corr_id,
        )
    except Exception:
        logger.exception(
            "billing_background_task_failed",
            extra={"corr_id": corr_id, "api_key_id": api_key_id},
        )
