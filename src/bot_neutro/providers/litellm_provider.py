"""LiteLLM-backed multi-provider LLM implementation."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from bot_neutro.providers.interfaces import LLMResult

logger = logging.getLogger(__name__)


class LiteLLMLLMProvider:
    """LLM provider that routes through LiteLLM with ordered fallbacks."""

    provider_id = "litellm-multi"

    def __init__(self) -> None:
        try:
            import litellm  # lazy import
        except ImportError as exc:
            raise RuntimeError("litellm no instalado. pip install litellm>=1.40.0") from exc
        self._litellm = litellm
        self._primary = os.getenv("LLM_PRIMARY_MODEL", "gpt-4o-mini")
        self._fallbacks = [
            model.strip()
            for model in os.getenv("LLM_FALLBACK_MODELS", "deepseek/deepseek-chat").split(",")
            if model.strip()
        ]
        if os.getenv("LLM_CACHE_ENABLED", "0") == "1":
            litellm.cache = litellm.Cache()

    def generate_reply_sync(
        self,
        prompt: str,
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate a reply synchronously using the primary model and fallbacks."""
        del context
        last_exc: Exception | None = None
        models = [self._primary, *self._fallbacks]
        for index, model in enumerate(models):
            if index > 0:
                logger.warning(
                    "litellm_fallback",
                    extra={"model": model, "primary_model": self._primary, "error": str(last_exc)},
                )
            try:
                return self._complete(prompt, model, **kwargs)
            except Exception as exc:
                last_exc = exc

        if last_exc is None:  # pragma: no cover - defensive; models always includes primary
            raise RuntimeError("No LiteLLM models configured")
        raise RuntimeError("All LiteLLM models failed") from last_exc

    def _complete(self, prompt: str, model: str, **kwargs: Any) -> LLMResult:
        started = time.time()
        response = self._litellm.completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        latency_ms = int((time.time() - started) * 1000)
        text = self._extract_text(response)
        model_used = str(getattr(response, "model", model) or model)
        tokens_used = self._extract_tokens_used(response)
        return LLMResult(
            text=text,
            latency_ms=latency_ms,
            model_used=model_used,
            tokens_used=tokens_used,
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        choices = getattr(response, "choices", [])
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        if isinstance(message, dict):
            content = message.get("content", "")
        else:
            content = getattr(message, "content", "")
        return str(content or "").strip()

    @staticmethod
    def _extract_tokens_used(response: Any) -> int:
        usage = getattr(response, "usage", None)
        if isinstance(usage, dict):
            total_tokens = usage.get("total_tokens", 0)
        else:
            total_tokens = getattr(usage, "total_tokens", 0)
        if isinstance(total_tokens, int):
            return total_tokens
        try:
            return int(total_tokens)
        except (TypeError, ValueError):
            return 0


__all__ = ["LiteLLMLLMProvider"]
