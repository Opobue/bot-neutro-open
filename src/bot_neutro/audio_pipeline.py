import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Protocol, TypedDict, TypeGuard, Union, cast

from memory.persist import MetricsCallback, persist_interaction

from .audio_storage import (
    AudioSession,
    AudioSessionRepository,
    get_default_audio_session_repository,
)
from .llm_providers import BaseLLMProvider, StubLLMProvider
from .metrics_runtime import METRICS
from .providers.interfaces import (
    STTProvider,
    STTResult,
    TTSProvider,
    TTSResult,
)
from .providers.stub import StubSTTProvider, StubTTSProvider
from .services.memory_store import get_memory_store
from .services.quota_guard import Decision, evaluate_quota
from .services.quota_policy_store import QuotaPolicyStore, get_quota_policy_store
from .services.usage_ledger import NoopUsageLedger, UsageEntry, UsageLedger


def _make_metrics_callback() -> MetricsCallback:
    def _callback(module: str, status: str) -> None:
        METRICS.inc_interaction_persist(module, status)
        if module == "stub":
            METRICS.inc_stub_ask_persist(status)

    return _callback


class OrchestratorProtocol(Protocol):
    def route(
        self, intent: str, context: Dict[str, Any]
    ) -> Optional[Dict[str, str]]: ...
class MemoryStoreProtocol(Protocol):
    def save_interaction(self, user_id: str, module: str, message: str) -> None: ...


class AudioRequestContext(TypedDict, total=False):
    corr_id: str
    api_key_id: str
    audio_bytes: bytes
    raw_audio: bytes
    mime_type: str
    language_hint: Optional[str]
    locale: Optional[str]
    user_external_id: Optional[str]
    client_meta: Optional[Dict[str, str]]
    client_metadata: Optional[Dict[str, str]]
    llm_tier: str
    input_seconds: float


class UsageMetrics(TypedDict):
    stt_ms: int
    llm_ms: int
    tts_ms: int
    total_ms: int
    provider_stt: str
    provider_llm: str
    provider_tts: str
    input_seconds: float
    output_seconds: float


class AudioResponseContext(TypedDict):
    transcript: str
    reply_text: str
    tts_url: Optional[str]
    usage: UsageMetrics
    session_id: Optional[str]
    corr_id: Optional[str]
    meta: Optional[Dict[str, str]]


class PipelineError(TypedDict):
    code: str
    message: str
    details: Optional[Dict[str, str]]


class AudioPipeline:
    def __init__(
        self,
        session_repo: AudioSessionRepository,
        stt_provider: STTProvider,
        tts_provider: TTSProvider,
        llm_provider: BaseLLMProvider,
        memory_store: MemoryStoreProtocol | None = None,
        usage_ledger: UsageLedger | None = None,
        quota_policy_store: QuotaPolicyStore | None = None,
        orchestrator: OrchestratorProtocol | None = None,
    ) -> None:
        self._repository = session_repo
        self._stt_provider = stt_provider
        self._tts_provider = tts_provider
        self._llm_provider = llm_provider
        self._orchestrator: OrchestratorProtocol | None = orchestrator
        self._memory_store = memory_store or get_memory_store()
        self._usage_ledger = usage_ledger or NoopUsageLedger()
        self._quota_policy_store = quota_policy_store or get_quota_policy_store()


    @staticmethod
    def _quota_guard_enabled() -> bool:
        return os.getenv("QUOTA_GUARD_ENABLED", "0") == "1"

    def _safe_record_usage(
        self,
        *,
        corr_id: str,
        api_key_id: str,
        user_id: str | None,
        stage: str,
        vendor: str,
        provider_id: str,
        units_type: str,
        units: float,
        outcome_detail: str | None = None,
        route: str = "/audio",
        success: bool = True,
    ) -> None:
        try:
            self._usage_ledger.record(
                UsageEntry(
                    correlation_id=corr_id,
                    route=route,
                    env=os.getenv("APP_ENV", "test"),
                    api_key_id=api_key_id or None,
                    user_id=user_id,
                    stage=stage,
                    vendor=vendor,
                    provider_id=provider_id,
                    units_type=units_type,
                    units=float(units),
                    success=success,
                    outcome_detail=outcome_detail,
                    meta=None,
                )
            )
        except Exception:
            return

    def _vendor_provider_from_instance(self, provider: object, stage: str) -> tuple[str, str]:
        name = provider.__class__.__name__.lower()
        if "azure" in name:
            return ("azure", f"azure-{stage}-v1")
        if "google" in name:
            return ("google", f"google-{stage}-v1")
        if "openai" in name:
            return ("openai", f"openai-{stage}-v1")
        if "stub" in name:
            return ("stub", f"stub-{stage}-v1")
        return ("stub", f"unknown-{stage}")

    def _evaluate_quota(
        self,
        *,
        vendor: str,
        provider_id: str,
        stage: str,
        units_type: str,
        projected_units: float,
        corr_id: str,
        api_key_id: str,
        user_id: str | None,
    ) -> tuple[Decision, dict[str, str], str | None]:
        if not self._quota_guard_enabled():
            return Decision.ALLOW, {}, None
        result = evaluate_quota(
            vendor=vendor,
            stage=stage,
            units_type=units_type,
            projected_units=projected_units,
            ledger=self._usage_ledger,
            policy_store=self._quota_policy_store,
            now_utc=datetime.now(timezone.utc),
        )
        if result.decision == Decision.WARN:
            return result.decision, {"quota_status": "warning"}, "quota.warning"
        if result.decision == Decision.FALLBACK:
            return (
                result.decision,
                {"quota_status": "fallback", "quota_detail": "quota.near_exhausted"},
                "quota.fallback",
            )
        if result.decision == Decision.SOFT_STOP:
            try:
                self._usage_ledger.record(
                    UsageEntry(
                        correlation_id=corr_id,
                        route="/audio",
                        env=os.getenv("APP_ENV", "test"),
                        api_key_id=api_key_id or None,
                        user_id=user_id,
                        stage=stage,
                        vendor=vendor,
                        provider_id=provider_id,
                        units_type=units_type,
                        units=float(projected_units),
                        success=False,
                        outcome_detail="quota.soft_stop",
                        meta=None,
                    )
                )
            except Exception:
                return result.decision, {}, "quota.soft_stop"
            return result.decision, {}, "quota.soft_stop"
        if result.decision == Decision.HARD_BLOCK:
            try:
                self._usage_ledger.record(
                    UsageEntry(
                        correlation_id=corr_id,
                        route="/audio",
                        env=os.getenv("APP_ENV", "test"),
                        api_key_id=api_key_id or None,
                        user_id=user_id,
                        stage=stage,
                        vendor=vendor,
                        provider_id=provider_id,
                        units_type=units_type,
                        units=float(projected_units),
                        success=False,
                        outcome_detail="quota.hard_block",
                        meta=None,
                    )
                )
            except Exception:
                return result.decision, {}, "quota.hard_block"
            return result.decision, {}, "quota.hard_block"
        return result.decision, {}, None

    @staticmethod
    def _extract_intent(metadata: Optional[Dict[str, str]]) -> Optional[str]:
        if not metadata:
            return None
        return metadata.get("intent")

    @staticmethod
    def _resolve_user_id(
        user_external_id: Optional[str],
        munay_user_id: Optional[str],
    ) -> Optional[str]:
        return user_external_id or munay_user_id

    def _save_progress_event(
        self,
        user_id: Optional[str],
        module_response: Dict[str, str],
    ) -> None:
        progress_event = module_response.get("progress_event")
        if not user_id or not progress_event:
            return
        persist_interaction(
            self._memory_store,
            user_id=user_id,
            module="assistant",
            message=f"progress_event:{progress_event}",
            response_text=module_response.get("response", ""),
            on_metric=_make_metrics_callback(),
        )

    def _error(
        self, code: str, message: str, details: Optional[Dict[str, str]] = None
    ) -> PipelineError:
        return PipelineError(code=code, message=message, details=details)

    @staticmethod
    def _is_pipeline_error(result: object) -> TypeGuard[PipelineError]:
        """Retorna True si result es un PipelineError (dict con clave 'code')."""
        return isinstance(result, dict) and "code" in result

    @staticmethod
    def _build_canonical_prompt(transcript: str, context: dict[str, object]) -> str:
        metadata = context.get("metadata") if isinstance(context, dict) else {}
        if not isinstance(metadata, dict):
            metadata = {}
        munay_context = str(metadata.get("munay_context", "") or "")
        return (
            "Responde en español, sin emojis, con foco práctico y privacidad. "
            f"Transcripción: {transcript.strip()} "
            f"Contexto_munay: {munay_context}"
        )

    def _build_usage(
        self,
        stt_result: STTResult,
        tts_result: TTSResult,
        *,
        stt_provider: STTProvider,
        llm_provider: BaseLLMProvider,
        tts_provider: TTSProvider,
    ) -> UsageMetrics:
        stt_ms = int(getattr(stt_provider, "latency_ms", 0))
        llm_ms = int(getattr(llm_provider, "latency_ms", 0))
        tts_ms = int(getattr(tts_provider, "latency_ms", 0))

        input_seconds = float(getattr(stt_provider, "input_seconds", 0.0))
        output_seconds = float(getattr(tts_provider, "output_seconds", 0.0))

        provider_stt = getattr(
            stt_result, "provider_id", getattr(stt_provider, "provider_id", "stt")
        )
        provider_llm = getattr(llm_provider, "provider_id", "llm")
        provider_tts = getattr(
            tts_result, "provider_id", getattr(tts_provider, "provider_id", "tts")
        )

        total_ms = stt_ms + llm_ms + tts_ms

        return UsageMetrics(
            stt_ms=stt_ms,
            llm_ms=llm_ms,
            tts_ms=tts_ms,
            total_ms=total_ms,
            provider_stt=provider_stt,
            provider_llm=provider_llm,
            provider_tts=provider_tts,
            input_seconds=input_seconds,
            output_seconds=output_seconds,
        )

    def _stage_stt(
        self,
        ctx: AudioRequestContext,
        corr_id: str,
        api_key_id: str,
        user_id: Optional[str],
        response_meta: dict[str, str],
    ) -> "STTResult | PipelineError":
        """Quota check STT + transcripción + registro de uso.

        Modifica response_meta in-place con quota warnings si los hay.
        Retorna STTResult en éxito, PipelineError si quota bloqueada o excepción.
        """
        audio_bytes = ctx.get("audio_bytes") or ctx.get("raw_audio")
        assert audio_bytes is not None  # guaranteed by process() guard
        locale = ctx.get("locale") or ctx.get("language_hint") or ""
        stt_vendor, stt_provider_id = self._vendor_provider_from_instance(
            self._stt_provider, "stt"
        )
        projected = float(ctx.get("input_seconds") or 1.0)
        decision, meta, outcome = self._evaluate_quota(
            vendor=stt_vendor,
            provider_id=stt_provider_id,
            stage="stt",
            units_type="audio_seconds",
            projected_units=projected,
            corr_id=corr_id,
            api_key_id=api_key_id,
            user_id=user_id,
        )
        response_meta.update(meta)
        if decision == Decision.SOFT_STOP:
            return self._error(code="quota_soft_stop", message="quota.soft_stop")
        if decision == Decision.HARD_BLOCK:
            return self._error(code="quota_hard_block", message="quota.hard_block")
        try:
            result = self._stt_provider.transcribe(audio_bytes, locale)
        except TimeoutError as exc:  # pragma: no cover - defensive branch
            return self._error(code="provider_timeout", message=str(exc))
        except Exception as exc:  # pragma: no cover - defensive branch
            return self._error(code="stt_error", message=str(exc))
        self._safe_record_usage(
            corr_id=corr_id,
            api_key_id=api_key_id,
            user_id=user_id,
            stage="stt",
            vendor=stt_vendor,
            provider_id=stt_provider_id,
            units_type="audio_seconds",
            units=projected,
            outcome_detail=outcome,
        )
        return result

    def _call_llm(
        self,
        llm_provider: "BaseLLMProvider",
        transcript: str,
        llm_context: dict[str, Any],
    ) -> "tuple[str, bool] | PipelineError":
        """Llama al LLM y retorna (reply_text, True). PipelineError si falla."""
        llm_prompt = self._build_canonical_prompt(transcript, llm_context)
        try:
            reply_text = llm_provider.generate_reply_sync(llm_prompt, llm_context)
            return reply_text, True
        except TimeoutError as exc:  # pragma: no cover - defensive branch
            return self._error(code="provider_timeout", message=str(exc))
        except Exception as exc:  # pragma: no cover - defensive branch
            return self._error(code="llm_error", message=str(exc))

    def _stage_llm(
        self,
        stt_result: STTResult,
        ctx: AudioRequestContext,
        corr_id: str,
        api_key_id: str,
        user_id: Optional[str],
        response_meta: dict[str, str],
    ) -> "tuple[str, BaseLLMProvider] | PipelineError":
        """Quota check LLM + routing orchestrador/LLM + registro de uso.

        Retorna (reply_text, provider_usado) en éxito, PipelineError si falla.
        """
        metadata = ctx.get("client_metadata") or ctx.get("client_meta")
        llm_tier = ctx.get("llm_tier", "freemium")
        intent = self._extract_intent(metadata)
        llm_context: dict[str, Any] = {
            "llm_tier": llm_tier,
            "metadata": metadata or {},
            "user_external_id": user_id,
        }
        projected = float(os.getenv("QUOTA_LLM_PROJECTED_TOKENS", "200"))
        base_vendor, base_provider_id = self._vendor_provider_from_instance(
            self._llm_provider, "llm"
        )
        decision, meta, outcome = self._evaluate_quota(
            vendor=base_vendor,
            provider_id=base_provider_id,
            stage="llm",
            units_type="tokens_total",
            projected_units=projected,
            corr_id=corr_id,
            api_key_id=api_key_id,
            user_id=user_id,
        )
        response_meta.update(meta)
        if decision == Decision.SOFT_STOP:
            return self._error(code="quota_soft_stop", message="quota.soft_stop")
        if decision == Decision.HARD_BLOCK:
            return self._error(code="quota_hard_block", message="quota.hard_block")

        if decision == Decision.FALLBACK:
            llm_provider: BaseLLMProvider = StubLLMProvider()
            llm_vendor, llm_provider_id = "stub", "stub-llm-v1"
        else:
            llm_provider = self._llm_provider
            llm_vendor, llm_provider_id = base_vendor, base_provider_id

        attempted_provider = "openai" if llm_vendor == "openai" else "stub"
        llm_called = False

        if intent and self._orchestrator is not None:
            orchestrated = self._orchestrator.route(intent, llm_context)
            if orchestrated is not None:
                self._save_progress_event(user_id, orchestrated)
                reply_text = orchestrated["response"]
            else:
                call_result = self._call_llm(llm_provider, stt_result.text, llm_context)
                if isinstance(call_result, dict) and "code" in call_result:
                    return call_result  # PipelineError
                reply_text, llm_called = call_result
        else:
            call_result = self._call_llm(llm_provider, stt_result.text, llm_context)
            if isinstance(call_result, dict) and "code" in call_result:
                return call_result  # PipelineError
            reply_text, llm_called = call_result

        if llm_called:
            effective = getattr(llm_provider, "provider_id", "stub")
            effective = "openai" if effective == "openai" else "stub"
            METRICS.inc_llm_requests_total(attempted_provider)
            METRICS.observe_llm_latency_ms(
                effective, float(getattr(llm_provider, "latency_ms", 0))
            )
            if effective == "stub":
                llm_vendor, llm_provider_id = "stub", "stub-llm-v1"

        self._safe_record_usage(
            corr_id=corr_id,
            api_key_id=api_key_id,
            user_id=user_id,
            stage="llm",
            vendor=llm_vendor,
            provider_id=llm_provider_id,
            units_type="tokens_total",
            units=projected,
            outcome_detail=outcome,
        )
        return reply_text, llm_provider

    def _stage_tts(
        self,
        reply_text: str,
        locale: str,
        corr_id: str,
        api_key_id: str,
        user_id: Optional[str],
        response_meta: dict[str, str],
    ) -> "TTSResult | PipelineError":
        """Quota check TTS + síntesis + registro de uso."""
        base_vendor, base_provider_id = self._vendor_provider_from_instance(
            self._tts_provider, "tts"
        )
        projected = float(len(reply_text))
        decision, meta, outcome = self._evaluate_quota(
            vendor=base_vendor,
            provider_id=base_provider_id,
            stage="tts",
            units_type="characters",
            projected_units=projected,
            corr_id=corr_id,
            api_key_id=api_key_id,
            user_id=user_id,
        )
        response_meta.update(meta)
        if decision == Decision.SOFT_STOP:
            return self._error(code="quota_soft_stop", message="quota.soft_stop")
        if decision == Decision.HARD_BLOCK:
            return self._error(code="quota_hard_block", message="quota.hard_block")

        if decision == Decision.FALLBACK:
            tts_provider: TTSProvider = StubTTSProvider()
            tts_vendor, tts_provider_id = "stub", "stub-tts-v1"
        else:
            tts_provider = self._tts_provider
            tts_vendor, tts_provider_id = base_vendor, base_provider_id

        try:
            result = tts_provider.synthesize(reply_text, locale, voice=None)
        except TimeoutError as exc:  # pragma: no cover - defensive branch
            return self._error(code="provider_timeout", message=str(exc))
        except Exception as exc:  # pragma: no cover - defensive branch
            return self._error(code="tts_error", message=str(exc))

        self._safe_record_usage(
            corr_id=corr_id,
            api_key_id=api_key_id,
            user_id=user_id,
            stage="tts",
            vendor=tts_vendor,
            provider_id=tts_provider_id,
            units_type="characters",
            units=projected,
            outcome_detail=outcome,
        )
        return result

    def _persist_session(
        self,
        *,
        stt_result: STTResult,
        tts_result: TTSResult,
        tts_provider: TTSProvider,
        llm_provider: BaseLLMProvider,
        reply_text: str,
        ctx: AudioRequestContext,
        corr_id: str,
        api_key_id: str,
        user_id: Optional[str],
        response_meta: dict[str, str],
    ) -> AudioResponseContext:
        """Construye usage metrics, crea AudioSession y retorna AudioResponseContext."""
        mime_type = ctx.get("mime_type", "")
        client_metadata = ctx.get("client_metadata") or ctx.get("client_meta")
        munay_context: Optional[str] = (client_metadata or {}).get("munay_context")
        requested_input_seconds = ctx.get("input_seconds")

        usage = self._build_usage(
            stt_result,
            tts_result,
            stt_provider=self._stt_provider,
            llm_provider=llm_provider,
            tts_provider=tts_provider,
        )
        if requested_input_seconds is not None and requested_input_seconds > 0:
            usage["input_seconds"] = float(requested_input_seconds)

        session_id = str(uuid.uuid4())
        tts_url = getattr(tts_result, "audio_url", None)

        session: AudioSession = {
            "id": session_id,
            "corr_id": corr_id,
            "api_key_id": api_key_id,
            "user_external_id": user_id,
            "created_at": datetime.now(timezone.utc),
            "request_mime_type": mime_type,
            "request_duration_seconds": None,
            "transcript": stt_result.text,
            "reply_text": reply_text,
            "tts_available": bool(tts_result.audio_bytes),
            "tts_storage_ref": tts_url,
            "usage_stt_ms": usage["stt_ms"],
            "usage_llm_ms": usage["llm_ms"],
            "usage_tts_ms": usage["tts_ms"],
            "usage_total_ms": usage["total_ms"],
            "provider_stt": usage["provider_stt"],
            "provider_llm": usage["provider_llm"],
            "provider_tts": usage["provider_tts"],
            "usage": {
                "input_seconds": usage["input_seconds"],
                "output_seconds": usage["output_seconds"],
                "stt_ms": usage["stt_ms"],
                "llm_ms": usage["llm_ms"],
                "tts_ms": usage["tts_ms"],
                "total_ms": usage["total_ms"],
                "providers": {
                    "stt": usage["provider_stt"],
                    "llm": usage["provider_llm"],
                    "tts": usage["provider_tts"],
                },
            },
            "meta_tags": {"context": munay_context} if munay_context else None,
            "client_meta": client_metadata,
        }
        self._repository.create(session)
        return AudioResponseContext(
            transcript=session["transcript"],
            reply_text=session["reply_text"],
            tts_url=session["tts_storage_ref"],
            usage=usage,
            session_id=session_id,
            corr_id=session["corr_id"],
            meta={**(session.get("meta_tags") or {}), **response_meta} or None,
        )

    def process(self, ctx: AudioRequestContext) -> Union[AudioResponseContext, PipelineError]:
        api_key_id = ctx.get("api_key_id")
        audio_bytes = ctx.get("audio_bytes") or ctx.get("raw_audio")
        mime_type = ctx.get("mime_type", "")
        if not api_key_id:
            return self._error(code="unauthorized", message="missing api key")
        if not audio_bytes:
            return self._error(code="bad_request", message="empty audio")
        if not mime_type.startswith("audio/"):
            return self._error(
                "unsupported_media_type", "unsupported media type", {"mime_type": mime_type}
            )
        client_metadata = ctx.get("client_metadata") or ctx.get("client_meta")
        munay_user_id = (client_metadata or {}).get("munay_user_id")
        corr_id = ctx.get("corr_id", str(uuid.uuid4()))
        user_id = self._resolve_user_id(ctx.get("user_external_id"), munay_user_id)
        locale = ctx.get("locale") or ctx.get("language_hint") or ""
        response_meta: dict[str, str] = {}

        stt_result = self._stage_stt(ctx, corr_id, api_key_id, user_id, response_meta)
        if self._is_pipeline_error(stt_result):
            return stt_result
        stt_ok = cast(STTResult, stt_result)
        llm_result = self._stage_llm(
            stt_ok, ctx, corr_id, api_key_id, user_id, response_meta
        )
        if self._is_pipeline_error(llm_result):
            return llm_result
        reply_text, llm_provider = cast(tuple[str, BaseLLMProvider], llm_result)
        tts_result = self._stage_tts(
            reply_text, locale, corr_id, api_key_id, user_id, response_meta
        )
        if self._is_pipeline_error(tts_result):
            return tts_result
        return self._persist_session(
            stt_result=stt_ok, tts_result=cast(TTSResult, tts_result),
            tts_provider=self._tts_provider, llm_provider=llm_provider,
            reply_text=reply_text, ctx=ctx, corr_id=corr_id,
            api_key_id=api_key_id, user_id=user_id, response_meta=response_meta,
        )



class StubAudioPipeline(AudioPipeline):
    def __init__(self, repository: AudioSessionRepository | None = None) -> None:
        super().__init__(
            repository or get_default_audio_session_repository(),
            StubSTTProvider(),
            StubTTSProvider(),
            StubLLMProvider(),
        )


__all__ = [
    "AudioRequestContext",
    "AudioResponseContext",
    "UsageMetrics",
    "PipelineError",
    "AudioPipeline",
    "StubAudioPipeline",
]
