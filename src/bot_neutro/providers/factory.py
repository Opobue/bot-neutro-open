import logging
import os
from typing import cast

from bot_neutro.llm_providers import BaseLLMProvider, OpenAILLMProvider, StubLLMProvider

from .azure import AzureSTTProvider, AzureTTSProvider
from .interfaces import STTProvider, TTSProvider
from .stub import StubSTTProvider, StubTTSProvider

logger = logging.getLogger(__name__)


def build_stt_provider() -> STTProvider:
    provider_name = os.getenv("AUDIO_STT_PROVIDER", "stub").lower()
    if provider_name == "azure":
        fallback = StubSTTProvider()
        return AzureSTTProvider.from_env(fallback=fallback)
    return StubSTTProvider()


def build_tts_provider() -> TTSProvider:
    provider_name = os.getenv("AUDIO_TTS_PROVIDER", "stub").lower()
    if provider_name == "azure":
        fallback = StubTTSProvider()
        return AzureTTSProvider.from_env(fallback=fallback)
    return StubTTSProvider()


def get_llm_provider() -> BaseLLMProvider:
    name = os.getenv("LLM_PROVIDER", "stub").lower()
    if name in {"", "stub"}:
        return StubLLMProvider()
    if name == "openai":
        return OpenAILLMProvider.from_env(fallback=StubLLMProvider())

    logger.warning("llm_provider_unknown", extra={"provider": name})
    return StubLLMProvider()


def build_llm_provider() -> BaseLLMProvider:
    if os.getenv("USE_LITELLM", "0") == "1":
        from bot_neutro.providers.litellm_provider import LiteLLMLLMProvider

        return cast(BaseLLMProvider, LiteLLMLLMProvider())
    return get_llm_provider()


__all__ = ["build_stt_provider", "build_tts_provider", "build_llm_provider", "get_llm_provider"]
