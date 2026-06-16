import asyncio
import hashlib
import json
import logging
import time
from typing import Any

from .config_llm import (
    get_llm_max_retries,
    get_llm_model_name,
    get_llm_seed,
    get_llm_timeout_ms,
    get_openai_api_key,
)
from .metrics_runtime import METRICS

logger = logging.getLogger(__name__)


def _sanitize_context(context: dict[str, Any]) -> dict[str, Any]:
    metadata = context.get("metadata") if isinstance(context, dict) else {}
    if not isinstance(metadata, dict):
        metadata = {}
    allowed_meta = {
        key: value
        for key, value in metadata.items()
        if key not in {"api_key_id", "user_external_id", "x-api-key"}
    }
    return {
        "llm_tier": context.get("llm_tier", "freemium"),
        "munay_context": allowed_meta.get("munay_context"),
        "client_meta": allowed_meta,
    }


def build_system_prompt(seed: str, prompt: str, context: dict[str, Any]) -> str:
    canonical_context = json.dumps(
        _sanitize_context(context),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    canonical = f"{seed}|{prompt}|{canonical_context}"
    deterministic_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return (
        "Eres el núcleo neutral de Bot Neutro. "
        "Responde en español, sin emojis, con máximo 4 frases y manteniendo privacidad. "
        f"Deterministic-Key:{deterministic_hash}"
    )


class BaseLLMProvider:
    provider_id = "llm"
    latency_ms = 0

    async def generate_reply(
        self, prompt: str, context: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError

    def generate_reply_sync(self, prompt: str, context: dict[str, Any]) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            reply, metrics = asyncio.run(self.generate_reply(prompt, context))
        else:
            raise RuntimeError("LLM sync wrapper called inside running loop")
        self.latency_ms = int(metrics.get("usage_llm_ms", self.latency_ms))
        self.provider_id = str(metrics.get("provider_llm", self.provider_id))
        return reply


class StubLLMProvider(BaseLLMProvider):
    provider_id = "stub"
    latency_ms = 200

    async def generate_reply(
        self, prompt: str, context: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        return (
            "stub reply text",
            {"usage_llm_ms": self.latency_ms, "provider_llm": self.provider_id},
        )


class OpenAILLMProvider(BaseLLMProvider):
    provider_id = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        seed: str,
        timeout_ms: int,
        max_retries: int,
        fallback: BaseLLMProvider,
        async_client: Any = None,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._seed = seed
        self._timeout_s = timeout_ms / 1000.0
        self._max_retries = max_retries
        self._fallback = fallback
        self._client = async_client
        self.latency_ms = 0

    @classmethod
    def from_env(
        cls,
        fallback: BaseLLMProvider | None = None,
        async_client: Any = None,
    ) -> "OpenAILLMProvider":
        api_key = get_openai_api_key()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return cls(
            api_key=api_key,
            model_name=get_llm_model_name(),
            seed=get_llm_seed(),
            timeout_ms=get_llm_timeout_ms(),
            max_retries=get_llm_max_retries(),
            fallback=fallback or StubLLMProvider(),
            async_client=async_client,
        )

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self._api_key)
        return self._client

    async def _attempt(self, prompt: str, context: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        started = time.perf_counter()
        client = self._get_client()
        system_prompt = build_system_prompt(self._seed, prompt, context)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        seed_material = hashlib.sha256(f"{self._seed}|{prompt}".encode("utf-8")).hexdigest()
        deterministic_seed = int(seed_material[:8], 16)
        create_kwargs: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 256,
            "seed": deterministic_seed,
        }
        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(**create_kwargs),
                timeout=self._timeout_s,
            )
        except Exception as exc:
            err_text = str(exc).lower()
            seed_not_supported = (
                "unexpected keyword argument" in err_text and "seed" in err_text
            ) or ("unrecognized" in err_text and "seed" in err_text)
            if not seed_not_supported:
                raise
            create_kwargs.pop("seed", None)
            response = await asyncio.wait_for(
                client.chat.completions.create(**create_kwargs),
                timeout=self._timeout_s,
            )
        reply = (response.choices[0].message.content or "").strip()
        usage_ms = (time.perf_counter() - started) * 1000
        return reply, {"usage_llm_ms": usage_ms, "provider_llm": self.provider_id}

    async def generate_reply(
        self, prompt: str, context: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            try:
                reply, metrics = await self._attempt(prompt, context)
                self.latency_ms = int(metrics["usage_llm_ms"])
                self.provider_id = str(metrics["provider_llm"])
                return reply, metrics
            except Exception as exc:
                logger.warning("llm_openai_error", exc_info=exc, extra={"attempt": attempt + 1})
                if attempt + 1 >= attempts:
                    METRICS.inc_llm_errors_total("openai")
                    fallback_reply, fallback_metrics = await self._fallback.generate_reply(
                        prompt, context
                    )
                    self.latency_ms = int(fallback_metrics.get("usage_llm_ms", 0))
                    self.provider_id = "stub"
                    return fallback_reply, {
                        "usage_llm_ms": float(self.latency_ms),
                        "provider_llm": "stub",
                        "fallback": True,
                        "error": str(exc),
                    }
        return "stub reply text", {"usage_llm_ms": 0.0, "provider_llm": "stub"}


__all__ = [
    "BaseLLMProvider",
    "StubLLMProvider",
    "OpenAILLMProvider",
    "build_system_prompt",
]
