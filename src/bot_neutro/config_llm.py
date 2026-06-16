import os


def get_llm_provider_name() -> str:
    return os.getenv("LLM_PROVIDER", "stub").strip().lower() or "stub"


def get_llm_seed() -> str:
    return os.getenv("LLM_SEED", "bot-neutro-seed")


def get_llm_model_name() -> str:
    return os.getenv("LLM_MODEL_NAME", os.getenv("OPENAI_MODEL_FREEMIUM", "gpt-3.5-turbo"))


def get_llm_timeout_ms() -> int:
    raw = os.getenv("LLM_TIMEOUT_MS", "30000")
    try:
        value = int(raw)
    except ValueError:
        return 30000
    return max(100, value)


def get_llm_max_retries() -> int:
    raw = os.getenv("LLM_MAX_RETRIES", "1")
    try:
        value = int(raw)
    except ValueError:
        return 1
    return max(0, value)


def get_openai_api_key() -> str | None:
    value = os.getenv("OPENAI_API_KEY")
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


__all__ = [
    "get_llm_provider_name",
    "get_llm_seed",
    "get_llm_model_name",
    "get_llm_timeout_ms",
    "get_llm_max_retries",
    "get_openai_api_key",
]
