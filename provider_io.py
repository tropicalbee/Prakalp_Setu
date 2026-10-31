from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Protocol

import httpx


DEFAULT_AUDIO_MAX_BYTES = 10 * 1024 * 1024
MIN_AUDIO_MAX_BYTES = 64 * 1024
MAX_AUDIO_MAX_BYTES = 25 * 1024 * 1024
DEFAULT_SPEECH_TIMEOUT_SECONDS = 30.0
DEFAULT_MODEL_TIMEOUT_SECONDS = 45.0
DEFAULT_FIRESTORE_TIMEOUT_SECONDS = 10.0
DEFAULT_CHAT_RUN_TIMEOUT_SECONDS = 90.0
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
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
    audio_max_bytes: int = DEFAULT_AUDIO_MAX_BYTES
    speech_timeout_seconds: float = DEFAULT_SPEECH_TIMEOUT_SECONDS
    model_timeout_seconds: float = DEFAULT_MODEL_TIMEOUT_SECONDS
    firestore_timeout_seconds: float = DEFAULT_FIRESTORE_TIMEOUT_SECONDS
    chat_run_timeout_seconds: float = DEFAULT_CHAT_RUN_TIMEOUT_SECONDS

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> ProviderIOSettings:
        values = os.environ if environment is None else environment
        groq_model = _model_setting(values, "GROQ_MODEL", DEFAULT_GROQ_MODEL)
        groq_router_model = _model_setting(values, "GROQ_ROUTER_MODEL", groq_model)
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
        firestore_timeout_seconds = _bounded_float_setting(
            values,
            "FIRESTORE_TIMEOUT_SECONDS",
            DEFAULT_FIRESTORE_TIMEOUT_SECONDS,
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
        return cls(
            groq_model=groq_model,
            groq_router_model=groq_router_model,
            audio_max_bytes=audio_max_bytes,
            speech_timeout_seconds=speech_timeout_seconds,
            model_timeout_seconds=model_timeout_seconds,
            firestore_timeout_seconds=firestore_timeout_seconds,
            chat_run_timeout_seconds=chat_run_timeout_seconds,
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
