from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Protocol, Sequence
from urllib.parse import urlsplit

import anyio
import httpx
from langchain_core.messages import AIMessage


DEFAULT_AUDIO_MAX_BYTES = 10 * 1024 * 1024
MIN_AUDIO_MAX_BYTES = 64 * 1024
MAX_AUDIO_MAX_BYTES = 25 * 1024 * 1024
DEFAULT_SPEECH_TIMEOUT_SECONDS = 30.0
DEFAULT_MODEL_TIMEOUT_SECONDS = 45.0
DEFAULT_CHAT_RUN_TIMEOUT_SECONDS = 90.0
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_NVIDIA_API_BASE = "https://integrate.api.nvidia.com/v1"
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
MODEL_PROVIDER_NAMES = ("nvidia", "gemini", "groq")
# Three router attempts have to fit in the orchestrator's 12 second router budget.
ROUTER_ATTEMPT_SECONDS = 4.5
# An answer attempt with another provider behind it gives up sooner than the last one.
ANSWER_FIRST_ATTEMPT_SECONDS = 8.0
ANSWER_ATTEMPT_SECONDS = 25.0
DEFAULT_SKIP_SECONDS = 60.0
MAX_SKIP_SECONDS = 600.0
# A slow reply or a server fault usually passes quickly.
TRANSIENT_SKIP_SECONDS = 30.0
MIN_SPEECH_TIMEOUT_SECONDS = 1.0
MAX_SPEECH_TIMEOUT_SECONDS = 120.0
SARVAM_SPEECH_TO_TEXT_URL = "https://api.sarvam.ai/speech-to-text"
UPLOAD_READ_CHUNK_BYTES = 64 * 1024

_CONTENT_TYPE_FAMILIES = {
    "audio/aac": ("aac", "aac"),
    "audio/flac": ("flac", "flac"),
    "audio/mp3": ("mpeg", "mp3"),
    "audio/mp4": ("mp4", "m4a"),
    "audio/mpeg": ("mpeg", "mp3"),
    "audio/ogg": ("ogg", "ogg"),
    "audio/wav": ("wav", "wav"),
    "audio/webm": ("webm", "webm"),
    "audio/x-m4a": ("mp4", "m4a"),
    "audio/x-wav": ("wav", "wav"),
}

logger = logging.getLogger("prakalp_setu")


class AsyncUpload(Protocol):
    content_type: str | None

    async def read(self, size: int = -1) -> bytes: ...


class ProviderInputError(ValueError):
    def __init__(self, status_code: int, user_message: str) -> None:
        super().__init__(user_message)
        self.status_code = status_code
        self.user_message = user_message


class SpeechProviderError(RuntimeError):
    def __init__(self, status_code: int, user_message: str) -> None:
        super().__init__(user_message)
        self.status_code = status_code
        self.user_message = user_message


@dataclass(frozen=True)
class ProviderIOSettings:
    groq_model: str = DEFAULT_GROQ_MODEL
    groq_router_model: str = DEFAULT_GROQ_MODEL
    groq_fallback_model: str | None = None
    audio_max_bytes: int = DEFAULT_AUDIO_MAX_BYTES
    speech_timeout_seconds: float = DEFAULT_SPEECH_TIMEOUT_SECONDS
    model_timeout_seconds: float = DEFAULT_MODEL_TIMEOUT_SECONDS
    chat_run_timeout_seconds: float = DEFAULT_CHAT_RUN_TIMEOUT_SECONDS
    model_providers: tuple[str, ...] = MODEL_PROVIDER_NAMES
    groq_api_key: str | None = field(default=None, repr=False)
    nvidia_api_key: str | None = field(default=None, repr=False)
    nvidia_model: str = DEFAULT_NVIDIA_MODEL
    nvidia_router_model: str = DEFAULT_NVIDIA_MODEL
    nvidia_api_base: str = DEFAULT_NVIDIA_API_BASE
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_router_model: str = DEFAULT_GEMINI_MODEL
    gemini_api_base: str = DEFAULT_GEMINI_API_BASE

    def api_key_for(self, provider: str) -> str | None:
        return getattr(self, f"{provider}_api_key")

    def models_for(self, provider: str) -> tuple[str, str]:
        """The answer model and the router model."""

        return getattr(self, f"{provider}_model"), getattr(self, f"{provider}_router_model")

    def active_providers(self) -> tuple[str, ...]:
        active = tuple(name for name in self.model_providers if self.api_key_for(name))
        if not active:
            raise RuntimeError(
                "No model provider has an API key. Set the key of a provider named in MODEL_PROVIDERS."
            )
        return active

    def describe_providers(self) -> list[dict[str, object]]:
        return [
            {
                "name": name,
                "model": self.models_for(name)[0],
                "router_model": self.models_for(name)[1],
                "key_configured": bool(self.api_key_for(name)),
            }
            for name in self.model_providers
        ]

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> ProviderIOSettings:
        values = os.environ if environment is None else environment
        groq_model = _model_setting(values, "GROQ_MODEL", DEFAULT_GROQ_MODEL)
        groq_router_model = _model_setting(values, "GROQ_ROUTER_MODEL", groq_model)
        groq_fallback_model = (
            _model_setting(values, "GROQ_FALLBACK_MODEL", "")
            if values.get("GROQ_FALLBACK_MODEL", "").strip()
            else None
        )
        audio_max_bytes = _bounded_int_setting(
            values,
            "AUDIO_MAX_BYTES",
            DEFAULT_AUDIO_MAX_BYTES,
            MIN_AUDIO_MAX_BYTES,
            MAX_AUDIO_MAX_BYTES,
        )
        speech_timeout_seconds = _bounded_float_setting(
            values,
            "SPEECH_TIMEOUT_SECONDS",
            DEFAULT_SPEECH_TIMEOUT_SECONDS,
            MIN_SPEECH_TIMEOUT_SECONDS,
            MAX_SPEECH_TIMEOUT_SECONDS,
        )
        model_timeout_seconds = _bounded_float_setting(
            values,
            "MODEL_TIMEOUT_SECONDS",
            DEFAULT_MODEL_TIMEOUT_SECONDS,
            MIN_SPEECH_TIMEOUT_SECONDS,
            MAX_SPEECH_TIMEOUT_SECONDS,
        )
        chat_run_timeout_seconds = _bounded_float_setting(
            values,
            "CHAT_RUN_TIMEOUT_SECONDS",
            DEFAULT_CHAT_RUN_TIMEOUT_SECONDS,
            MIN_SPEECH_TIMEOUT_SECONDS,
            300.0,
        )
        nvidia_model = _model_setting(values, "NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL)
        gemini_model = _model_setting(values, "GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        return cls(
            groq_model=groq_model,
            groq_router_model=groq_router_model,
            groq_fallback_model=groq_fallback_model,
            audio_max_bytes=audio_max_bytes,
            speech_timeout_seconds=speech_timeout_seconds,
            model_timeout_seconds=model_timeout_seconds,
            chat_run_timeout_seconds=chat_run_timeout_seconds,
            model_providers=_provider_order(values),
            groq_api_key=_key_setting(values, "GROQ_API_KEY"),
            nvidia_api_key=_key_setting(values, "NVIDIA_API_KEY"),
            nvidia_model=nvidia_model,
            nvidia_router_model=_model_setting(values, "NVIDIA_ROUTER_MODEL", nvidia_model),
            nvidia_api_base=_base_url_setting(values, "NVIDIA_API_BASE", DEFAULT_NVIDIA_API_BASE),
            gemini_api_key=(
                _key_setting(values, "GEMINI_API_KEY") or _key_setting(values, "GOOGLE_API_KEY")
            ),
            gemini_model=gemini_model,
            gemini_router_model=_model_setting(values, "GEMINI_ROUTER_MODEL", gemini_model),
            gemini_api_base=_base_url_setting(values, "GEMINI_API_BASE", DEFAULT_GEMINI_API_BASE),
        )


def _model_setting(
    environment: Mapping[str, str],
    name: str,
    default: str,
) -> str:
    value = environment.get(name, default).strip()
    if not value or len(value) > 200 or any(character.isspace() for character in value):
        raise RuntimeError(f"{name} must be a non-empty model identifier")
    return value


def _provider_order(environment: Mapping[str, str]) -> tuple[str, ...]:
    raw_value = environment.get("MODEL_PROVIDERS", "")
    names = tuple(dict.fromkeys(
        name.strip().lower() for name in raw_value.split(",") if name.strip()
    ))
    if any(name not in MODEL_PROVIDER_NAMES for name in names):
        raise RuntimeError(f"MODEL_PROVIDERS may only name {', '.join(MODEL_PROVIDER_NAMES)}")
    return names or MODEL_PROVIDER_NAMES


def _key_setting(environment: Mapping[str, str], name: str) -> str | None:
    value = environment.get(name, "").strip()
    # A bad header value would be quoted back in the HTTP library's error.
    if value and not all("!" <= character <= "~" for character in value):
        raise RuntimeError(f"{name} contains characters that an API key cannot have")
    return value or None


def _base_url_setting(environment: Mapping[str, str], name: str, default: str) -> str:
    value = environment.get(name, "").strip() or default
    try:
        parts = urlsplit(value)
        parts.port  # Raises for a port that is not a number.
    except ValueError:
        parts = None
    if parts is None or not parts.hostname or not (
        parts.scheme == "https"
        or (parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1"})
    ):
        raise RuntimeError(f"{name} must be an https URL, or http on localhost")
    return value.rstrip("/")


class ModelProviderError(RuntimeError):
    """A failed model call. It never holds the key, the request or the response body."""

    def __init__(
        self,
        provider: str,
        reason: str,
        *,
        status_code: int | None = None,
        retry_after: str | None = None,
        unreachable: bool = False,
    ) -> None:
        super().__init__(f"{provider} model call failed: {reason}")
        self.status_code = status_code
        self.unreachable = unreachable
        # The orchestrator reads the wait from response.headers, as with the Groq client.
        self.response = SimpleNamespace(
            headers={} if retry_after is None else {"retry-after": retry_after}
        )


_MESSAGE_ROLES = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}
# Gemini rejects a replayed tool call without its signature; this value stands in for another provider's.
_NO_SIGNATURE = {"google": {"thought_signature": "skip_thought_signature_validator"}}


def _wire_message(message: Any, provider: str) -> dict[str, object]:
    wire: dict[str, object] = {"role": _MESSAGE_ROLES[message.type], "content": message.content}
    if message.type == "tool":
        wire["tool_call_id"] = message.tool_call_id
    calls = getattr(message, "tool_calls", None)
    if not calls:
        return wire
    signatures = message.additional_kwargs.get("extra_content", {}) if provider == "gemini" else {}
    wire["content"] = message.content or None
    wire["tool_calls"] = [
        {
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["args"], ensure_ascii=False)},
            **({"extra_content": signatures.get(call["id"], _NO_SIGNATURE)} if provider == "gemini" else {}),
        }
        for call in calls
    ]
    return wire


def _reply_message(message: Mapping[str, Any]) -> AIMessage:
    """A chat completions reply with its tool calls; arguments that are not an object stay invalid."""

    calls, invalid, signatures = [], [], {}
    for position, call in enumerate(message.get("tool_calls") or ()):
        call_id = str(call.get("id") or f"call_{position}")
        name, raw = str(call["function"]["name"]), call["function"].get("arguments")
        if "extra_content" in call:
            signatures[call_id] = call["extra_content"]
        try:
            arguments = json.loads(raw)
        except (ValueError, TypeError):
            arguments = None
        if isinstance(arguments, dict):
            calls.append({"name": name, "args": arguments, "id": call_id})
        else:
            invalid.append({"name": name, "args": str(raw), "id": call_id, "error": "invalid arguments"})
    return AIMessage(
        content=message.get("content") or "",
        tool_calls=calls,
        invalid_tool_calls=invalid,
        additional_kwargs={"extra_content": signatures} if signatures else {},
    )


async def ainvoke_with_tools(model: Any, messages: Sequence[Any], tools: Sequence[object] | None) -> Any:
    if not tools:
        return await model.ainvoke(messages)
    # LangChain clients such as ChatGroq bind tools; the models here take them per call.
    if hasattr(model, "bind_tools"):
        return await model.bind_tools(list(tools)).ainvoke(messages)
    return await model.ainvoke(messages, tools=tools)


class WithTools:
    """A model with the tools of one call, for code that only knows ainvoke(messages)."""

    def __init__(self, model: Any, tools: Sequence[object]) -> None:
        self._model = model
        self._tools = tools

    async def ainvoke(self, messages: Sequence[Any]) -> Any:
        return await ainvoke_with_tools(self._model, messages, self._tools)


class OpenAICompatibleModel:
    def __init__(
        self,
        provider: str,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_tokens: int,
        timeout_seconds: float = DEFAULT_MODEL_TIMEOUT_SECONDS,
        json_mode: bool = False,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._provider = provider
        self._url = f"{base_url}/chat/completions"
        self._api_key = api_key
        self._timeout = httpx.Timeout(timeout_seconds)
        self._http_client = http_client
        self._options: dict[str, object] = {"model": model, "temperature": 0, "max_tokens": max_tokens}
        if model.startswith("openai/gpt-oss"):
            self._options["reasoning_effort"] = "low"
        if provider == "nvidia" and model.startswith("nvidia/nemotron"):
            # Thinking takes several seconds and can leave the content empty.
            self._options["chat_template_kwargs"] = {"enable_thinking": False}
        if json_mode:
            self._options["response_format"] = {"type": "json_object"}

    async def ainvoke(
        self, messages: Sequence[Any], *, tools: Sequence[object] | None = None,
    ) -> AIMessage:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(follow_redirects=False)
        payload = {
            **self._options,
            "messages": [_wire_message(message, self._provider) for message in messages],
            **({"tools": list(tools)} if tools else {}),
        }
        try:
            response = await self._http_client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload,
                timeout=self._timeout,
            )
        except httpx.TimeoutException:
            raise ModelProviderError(self._provider, "timeout", unreachable=True) from None
        except httpx.HTTPError as error:
            raise ModelProviderError(
                self._provider, type(error).__name__, unreachable=True,
            ) from None
        if response.status_code != 200:
            raise ModelProviderError(
                self._provider,
                f"HTTP {response.status_code}",
                status_code=response.status_code,
                retry_after=response.headers.get("retry-after"),
            )
        try:
            message = response.json()["choices"][0]["message"]
            if tools and message.get("tool_calls"):
                return _reply_message(message)
            content = message["content"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelProviderError(self._provider, "invalid response") from None
        if not isinstance(content, str) or not content.strip():
            raise ModelProviderError(self._provider, "empty response")
        return AIMessage(content=content)


def http_model(
    settings: ProviderIOSettings,
    provider: str,
    model: str,
    *,
    max_tokens: int,
    json_mode: bool,
) -> OpenAICompatibleModel:
    return OpenAICompatibleModel(
        provider,
        base_url=getattr(settings, f"{provider}_api_base"),
        api_key=settings.api_key_for(provider),
        model=model,
        max_tokens=max_tokens,
        timeout_seconds=settings.model_timeout_seconds,
        json_mode=json_mode,
    )


def _is_unreachable(error: Exception) -> bool:
    return (
        isinstance(error, TimeoutError)
        or getattr(error, "unreachable", False)
        # The Groq client's own errors.
        or type(error).__name__ in {"APIConnectionError", "APITimeoutError"}
    )


def _is_transient(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    return _is_unreachable(error) or (isinstance(status, int) and status >= 500)


def _skip_seconds(error: Exception) -> float:
    if _is_transient(error):
        return TRANSIENT_SKIP_SECONDS
    status = getattr(error, "status_code", None)
    if status in {401, 403, 404, 410}:
        return MAX_SKIP_SECONDS
    if status != 429:
        return 0.0
    try:
        wait = float(error.response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_SKIP_SECONDS
    return min(wait, MAX_SKIP_SECONDS) if wait >= 0 else DEFAULT_SKIP_SECONDS


class ModelChain:
    """Tries each model in order until one answers."""

    def __init__(
        self,
        entries: Sequence[tuple[str, Any]],
        *,
        attempt_timeout: float | None = None,
        last_timeout: float | None = None,
        rests: dict[tuple[str, str | None], tuple[float, Exception]] | None = None,
        model_ids: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._entries = tuple(entries)
        self._attempt_timeout = attempt_timeout
        self._last_timeout = last_timeout
        # Chains given the same dict share their rests.
        self._rests = {} if rests is None else rests
        self._model_ids = dict(model_ids or {})
        self._clock = clock
        self.last_provider: str | None = None

    def _rest_keys(self, name: str) -> tuple[tuple[str, str | None], tuple[str, str | None]]:
        """The key for the provider entry, and the key for its model."""

        return (name, None), (name.removesuffix("-fallback"), self._model_ids.get(name, name))

    def _resting(self, name: str) -> tuple[float, Exception | None]:
        return max(
            (self._rests.get(key, (0.0, None)) for key in self._rest_keys(name)),
            key=lambda rest: rest[0],
        )

    async def ainvoke(
        self, messages: Sequence[Any], *, tools: Sequence[object] | None = None,
    ) -> Any:
        now = self._clock()
        usable = [entry for entry in self._entries if self._resting(entry[0])[0] <= now]
        # With everyone resting, the one due back first is still better than no answer.
        usable = usable or [min(self._entries, key=lambda entry: self._resting(entry[0])[0])]
        # Once those fail, a provider resting after a passing fault is better than no answer.
        retries = [
            entry for entry in self._entries
            if entry not in usable and _is_transient(self._resting(entry[0])[1])
        ]
        failure: Exception | None = None
        for position, (name, model) in enumerate((*usable, *retries)):
            # Retries get the short limit, so a turn takes no longer than with nobody resting.
            limit = self._last_timeout if position == len(usable) - 1 else self._attempt_timeout
            try:
                with anyio.fail_after(limit):
                    response = await ainvoke_with_tools(model, messages, tools)
                content = response.content
                if not (content.strip() if isinstance(content, str) else content) and not (
                    getattr(response, "tool_calls", None) or getattr(response, "invalid_tool_calls", None)
                ):
                    raise ModelProviderError(name, "empty response")
            except Exception as error:
                failure = error
                wait = _skip_seconds(error)
                if wait:
                    provider_key, model_key = self._rest_keys(name)
                    gone = getattr(error, "status_code", None) in {404, 410}
                    self._rests[model_key if gone else provider_key] = (self._clock() + wait, error)
                logger.warning(
                    "Model provider failed provider=%s error_type=%s status=%s",
                    name, type(error).__name__, getattr(error, "status_code", None),
                )
                continue
            self.last_provider = name
            logger.info("Model answered provider=%s", name)
            return response
        raise failure


def chain_models(entries: Sequence[tuple[str, Any]], **chain_options: Any) -> Any:
    # One model needs no chain: it is always the one to try.
    if len(entries) == 1:
        return entries[0][1]
    return ModelChain(entries, **chain_options)


@dataclass(frozen=True)
class ValidatedAudio:
    content: bytes
    content_type: str
    provider_filename: str


def _bounded_int_setting(
    environment: Mapping[str, str],
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    raw_value = environment.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


def _bounded_float_setting(
    environment: Mapping[str, str],
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    raw_value = environment.get(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


def _detected_audio_family(content: bytes) -> str | None:
    if len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WAVE":
        return "wav"
    if content.startswith(b"ID3") or (
        len(content) >= 2
        and content[0] == 0xFF
        and content[1] & 0xE0 == 0xE0
        and content[1] & 0x06 != 0
    ):
        return "mpeg"
    if content.startswith(b"OggS"):
        return "ogg"
    if content.startswith(b"\x1aE\xdf\xa3"):
        return "webm"
    if len(content) >= 12 and content[4:8] == b"ftyp":
        return "mp4"
    if content.startswith(b"fLaC"):
        return "flac"
    if (
        len(content) >= 2
        and content[0] == 0xFF
        and content[1] & 0xF6 in {0xF0, 0xF2}
    ):
        return "aac"
    return None


async def read_validated_audio(
    upload: AsyncUpload,
    *,
    max_bytes: int = DEFAULT_AUDIO_MAX_BYTES,
) -> ValidatedAudio:
    raw_content_type = upload.content_type or ""
    content_type = raw_content_type.partition(";")[0].strip().lower()
    family_and_extension = _CONTENT_TYPE_FAMILIES.get(content_type)
    if family_and_extension is None:
        raise ProviderInputError(
            415,
            "Unsupported audio type. Upload WAV, MP3, WebM, OGG, MP4, AAC, or FLAC audio.",
        )

    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        remaining_with_sentinel = max_bytes - total_bytes + 1
        chunk = await upload.read(min(UPLOAD_READ_CHUNK_BYTES, remaining_with_sentinel))
        if not chunk:
            break
        chunks.append(chunk)
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise ProviderInputError(
                413,
                f"Audio exceeds the {max_bytes}-byte upload limit.",
            )

    content = b"".join(chunks)
    if not content:
        raise ProviderInputError(400, "Audio upload is empty.")

    expected_family, extension = family_and_extension
    if _detected_audio_family(content) != expected_family:
        raise ProviderInputError(
            415,
            "Audio content does not match its declared type.",
        )

    return ValidatedAudio(
        content=content,
        content_type=content_type,
        provider_filename=f"recording.{extension}",
    )


class SpeechTranscriptionClient:
    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        api_key: str | None,
        timeout_seconds: float = DEFAULT_SPEECH_TIMEOUT_SECONDS,
    ) -> None:
        self._http_client = http_client
        self._api_key = api_key
        self._timeout = httpx.Timeout(timeout_seconds)

    async def transcribe(
        self,
        audio: ValidatedAudio,
        *,
        language_code: str,
    ) -> str:
        if not self._api_key:
            raise SpeechProviderError(
                503,
                "Speech transcription is not configured.",
            )

        try:
            response = await self._http_client.post(
                SARVAM_SPEECH_TO_TEXT_URL,
                headers={"api-subscription-key": self._api_key},
                files={
                    "file": (
                        audio.provider_filename,
                        audio.content,
                        audio.content_type,
                    )
                },
                data={"model": "saaras:v3", "language_code": language_code},
                timeout=self._timeout,
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise SpeechProviderError(
                504,
                "Speech transcription timed out. Please try again.",
            ) from exc
        except (httpx.HTTPStatusError, httpx.RequestError) as exc:
            raise SpeechProviderError(
                502,
                "Speech transcription is temporarily unavailable.",
            ) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise SpeechProviderError(
                502,
                "Speech transcription returned an invalid response.",
            ) from exc

        transcript = payload.get("transcript") if isinstance(payload, dict) else None
        if not isinstance(transcript, str):
            raise SpeechProviderError(
                502,
                "Speech transcription returned an invalid response.",
            )
        return transcript.strip()
