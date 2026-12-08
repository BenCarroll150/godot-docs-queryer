import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


_CONFIG_PATH = Path(__file__).with_name("godot_docs_queryer.toml")


@dataclass(frozen=True)
class GodotDocsSettings:
    version: str
    language: str
    local_dir: Path
    cache_dir: Path
    download_timeout_seconds: float

    @property
    def base_url(self) -> str:
        return f"https://docs.godotengine.org/{self.language}/{self.version}/"

    @property
    def version_cache_dir(self) -> Path:
        return self.cache_dir / self.language / self.version


@dataclass(frozen=True)
class ChatSettings:
    api_url: str
    model: str
    tokenizer: str
    api_key_env: str
    system_prompt: str
    temperature: float
    max_new_tokens: int
    max_context_length: int
    request_timeout_seconds: float

    def system_prompt_for(self, docs_base_url: str) -> str:
        return self.system_prompt.replace("{docs_base_url}", docs_base_url)


@dataclass(frozen=True)
class EmbeddingsSettings:
    model: str
    max_chunk_length: int
    overlap_tokens: int


@dataclass(frozen=True)
class RetrievalSettings:
    max_results: int
    similarity_threshold: float
    balance_sources: bool


@dataclass(frozen=True)
class PathsSettings:
    processed_docs: Path
    logs: Path


@dataclass(frozen=True)
class AppSettings:
    godot_docs: GodotDocsSettings
    chat: ChatSettings
    embeddings: EmbeddingsSettings
    retrieval: RetrievalSettings
    paths: PathsSettings


def _section(settings: dict[str, Any], name: str) -> dict[str, Any]:
    value = settings.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section [{name}] must be a table.")
    return value


def _value(
    section: dict[str, Any],
    section_name: str,
    key: str,
    default: Any,
    expected_type: type,
) -> Any:
    value = section.get(key, default)
    if expected_type is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if type(value) is not expected_type:
        raise ValueError(
            f"Configuration value [{section_name}].{key} must be "
            f"{expected_type.__name__}."
        )
    return value


def _configured_path(value: str, config_dir: Path) -> Path:
    if not value:
        raise ValueError("Configured paths must not be empty.")
    path = Path(value).expanduser()
    return path if path.is_absolute() else config_dir / path


def load_app_settings(config_path: Path = _CONFIG_PATH) -> AppSettings:
    """Load and validate application settings from the TOML configuration."""
    config_path = Path(config_path)
    with config_path.open("rb") as config_file:
        raw_settings = tomllib.load(config_file)

    docs = _section(raw_settings, "godot_docs")
    chat = _section(raw_settings, "chat")
    embeddings = _section(raw_settings, "embeddings")
    retrieval = _section(raw_settings, "retrieval")
    paths = _section(raw_settings, "paths")

    version = _value(docs, "godot_docs", "version", "4.4", str)
    if not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", version):
        raise ValueError("godot_docs.version must be a release number, such as '4.4'.")
    language = _value(docs, "godot_docs", "language", "en", str)
    if not re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z0-9]+)*", language):
        raise ValueError("godot_docs.language must be a valid language code, such as 'en'.")
    docs_timeout = _value(
        docs,
        "godot_docs",
        "download_timeout_seconds",
        30.0,
        float,
    )
    if not math.isfinite(docs_timeout) or docs_timeout <= 0:
        raise ValueError("godot_docs.download_timeout_seconds must be greater than zero.")

    api_url = _value(
        chat,
        "chat",
        "api_url",
        "http://localhost:8000/v1/chat/completions",
        str,
    )
    parsed_api_url = urlsplit(api_url)
    if parsed_api_url.scheme not in {"http", "https"} or not parsed_api_url.netloc:
        raise ValueError("chat.api_url must be an absolute HTTP or HTTPS URL.")

    max_new_tokens = _value(chat, "chat", "max_new_tokens", 8192, int)
    max_context_length = _value(chat, "chat", "max_context_length", 32768, int)
    request_timeout = _value(chat, "chat", "request_timeout_seconds", 300.0, float)
    temperature = _value(chat, "chat", "temperature", 0.7, float)
    if (
        max_new_tokens < 1
        or max_context_length < 1
        or not math.isfinite(request_timeout)
        or request_timeout <= 0
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError(
            "Chat token limits and timeout must be positive, and temperature must be non-negative."
        )

    max_chunk_length = _value(embeddings, "embeddings", "max_chunk_length", 512, int)
    overlap_tokens = _value(embeddings, "embeddings", "overlap_tokens", 25, int)
    if max_chunk_length < 8 or overlap_tokens < 0 or overlap_tokens >= max_chunk_length - 2:
        raise ValueError(
            "embeddings.max_chunk_length must be at least 8 and overlap_tokens must be "
            "non-negative and smaller than max_chunk_length - 2."
        )

    max_results = _value(retrieval, "retrieval", "max_results", 5, int)
    similarity_threshold = _value(
        retrieval,
        "retrieval",
        "similarity_threshold",
        0.5,
        float,
    )
    if (
        max_results < 1
        or not math.isfinite(similarity_threshold)
        or not 0 <= similarity_threshold <= 1
    ):
        raise ValueError(
            "retrieval.max_results must be positive and "
            "retrieval.similarity_threshold must be between 0 and 1."
        )

    config_dir = config_path.parent
    chat_model = _value(
        chat,
        "chat",
        "model",
        "JunHowie/Qwen3-8B-GPTQ-Int4",
        str,
    )
    chat_tokenizer = _value(chat, "chat", "tokenizer", chat_model, str)
    embedding_model = _value(
        embeddings,
        "embeddings",
        "model",
        "intfloat/e5-base-v2",
        str,
    )
    if not chat_model.strip() or not chat_tokenizer.strip() or not embedding_model.strip():
        raise ValueError("chat.model, chat.tokenizer, and embeddings.model must not be empty.")

    return AppSettings(
        godot_docs=GodotDocsSettings(
            version=version,
            language=language,
            local_dir=_configured_path(
                _value(docs, "godot_docs", "local_dir", "godot-docs", str),
                config_dir,
            ),
            cache_dir=_configured_path(
                _value(docs, "godot_docs", "cache_dir", ".cache/godot-docs", str),
                config_dir,
            ),
            download_timeout_seconds=docs_timeout,
        ),
        chat=ChatSettings(
            api_url=api_url,
            model=chat_model,
            tokenizer=chat_tokenizer,
            api_key_env=_value(chat, "chat", "api_key_env", "", str),
            system_prompt=_value(
                chat,
                "chat",
                "system_prompt",
                "You are a helpful, friendly, and knowledgeable AI assistant.",
                str,
            ),
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            max_context_length=max_context_length,
            request_timeout_seconds=request_timeout,
        ),
        embeddings=EmbeddingsSettings(
            model=embedding_model,
            max_chunk_length=max_chunk_length,
            overlap_tokens=overlap_tokens,
        ),
        retrieval=RetrievalSettings(
            max_results=max_results,
            similarity_threshold=similarity_threshold,
            balance_sources=_value(
                retrieval,
                "retrieval",
                "balance_sources",
                True,
                bool,
            ),
        ),
        paths=PathsSettings(
            processed_docs=_configured_path(
                _value(paths, "paths", "processed_docs", "processed_docs", str),
                config_dir,
            ),
            logs=_configured_path(
                _value(paths, "paths", "logs", "logs", str),
                config_dir,
            ),
        ),
    )
