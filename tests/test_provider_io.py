import asyncio
import unittest

import httpx

from provider_io import (
    DEFAULT_GROQ_MODEL,
    ProviderIOSettings,
    ProviderInputError,
    SpeechProviderError,
    SpeechTranscriptionClient,
    ValidatedAudio,
    read_validated_audio,
)


class FakeUpload:
    def __init__(self, content: bytes, content_type: str | None) -> None:
        self.content_type = content_type
        self._content = content
        self._position = 0
        self.read_sizes: list[int] = []

    async def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if self._position >= len(self._content):
            return b""
        end = len(self._content) if size < 0 else self._position + size
        chunk = self._content[self._position:end]
        self._position += len(chunk)
        return chunk


class AudioValidationTests(unittest.TestCase):
    def test_valid_webm_audio_is_read_in_bounded_chunks(self) -> None:
        upload = FakeUpload(b"\x1aE\xdf\xa3" + b"audio-data", "audio/webm;codecs=opus")

        audio = asyncio.run(read_validated_audio(upload, max_bytes=1_024))

        self.assertEqual(audio.content, b"\x1aE\xdf\xa3" + b"audio-data")
        self.assertEqual(audio.content_type, "audio/webm")
        self.assertEqual(audio.provider_filename, "recording.webm")
        self.assertLessEqual(max(upload.read_sizes), 1_025)

    def test_oversized_audio_fails_after_reading_only_one_sentinel_byte(self) -> None:
        upload = FakeUpload(b"\x1aE\xdf\xa3" + b"x" * 100, "audio/webm")

        with self.assertRaisesRegex(ProviderInputError, "upload limit") as raised:
            asyncio.run(read_validated_audio(upload, max_bytes=8))

        self.assertEqual(raised.exception.status_code, 413)
        self.assertEqual(upload._position, 9)

    def test_empty_unsupported_and_mismatched_audio_are_rejected(self) -> None:
        cases = (
            (FakeUpload(b"", "audio/wav"), 400),
            (FakeUpload(b"plain text", "text/plain"), 415),
            (FakeUpload(b"\x1aE\xdf\xa3data", "audio/wav"), 415),
        )
        for upload, expected_status in cases:
            with self.subTest(content_type=upload.content_type):
                with self.assertRaises(ProviderInputError) as raised:
                    asyncio.run(read_validated_audio(upload, max_bytes=1_024))
                self.assertEqual(raised.exception.status_code, expected_status)


class SpeechTranscriptionClientTests(unittest.IsolatedAsyncioTestCase):
    audio = ValidatedAudio(
        content=b"\x1aE\xdf\xa3audio",
        content_type="audio/webm",
        provider_filename="recording.webm",
    )

    async def test_successful_response_returns_trimmed_transcript(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["api-subscription-key"], "test-key")
            self.assertEqual(
                str(request.url),
                "https://api.sarvam.ai/speech-to-text",
            )
            return httpx.Response(200, json={"transcript": "  hello  "})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http_client:
            client = SpeechTranscriptionClient(
                http_client,
                api_key="test-key",
                timeout_seconds=5,
            )
            transcript = await client.transcribe(
                self.audio,
                language_code="en-IN",
            )

        self.assertEqual(transcript, "hello")

    async def test_missing_api_key_fails_without_making_a_request(self) -> None:
        request_made = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal request_made
            request_made = True
            return httpx.Response(200, json={"transcript": "hello"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http_client:
            client = SpeechTranscriptionClient(http_client, api_key=None)
            with self.assertRaises(SpeechProviderError) as raised:
                await client.transcribe(self.audio, language_code="en-IN")

        self.assertEqual(raised.exception.status_code, 503)
        self.assertFalse(request_made)

    async def test_timeout_and_upstream_failures_return_controlled_errors(self) -> None:
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("provider details", request=request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(timeout_handler)
        ) as http_client:
            client = SpeechTranscriptionClient(http_client, api_key="test-key")
            with self.assertRaises(SpeechProviderError) as raised:
                await client.transcribe(self.audio, language_code="en-IN")
            self.assertEqual(raised.exception.status_code, 504)
            self.assertNotIn("provider details", raised.exception.user_message)

        def failure_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, request=request, text="private upstream error")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(failure_handler)
        ) as http_client:
            client = SpeechTranscriptionClient(http_client, api_key="test-key")
            with self.assertRaises(SpeechProviderError) as raised:
                await client.transcribe(self.audio, language_code="en-IN")
            self.assertEqual(raised.exception.status_code, 502)
            self.assertNotIn("private upstream error", raised.exception.user_message)

    async def test_invalid_provider_payload_is_rejected(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, request=request, json={"unexpected": True})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http_client:
            client = SpeechTranscriptionClient(http_client, api_key="test-key")
            with self.assertRaises(SpeechProviderError) as raised:
                await client.transcribe(self.audio, language_code="en-IN")

        self.assertEqual(raised.exception.status_code, 502)


class ProviderSettingsTests(unittest.TestCase):
    def test_provider_limits_are_configurable_within_bounds(self) -> None:
        settings = ProviderIOSettings.from_environment(
            {
                "AUDIO_MAX_BYTES": "1048576",
                "SPEECH_TIMEOUT_SECONDS": "12.5",
                "MODEL_TIMEOUT_SECONDS": "20",
                "FIRESTORE_TIMEOUT_SECONDS": "5",
                "CHAT_RUN_TIMEOUT_SECONDS": "60",
                "GROQ_MODEL": "openai/gpt-oss-120b",
            }
        )

        self.assertEqual(settings.audio_max_bytes, 1_048_576)
        self.assertEqual(settings.speech_timeout_seconds, 12.5)
        self.assertEqual(settings.model_timeout_seconds, 20)
        self.assertEqual(settings.firestore_timeout_seconds, 5)
        self.assertEqual(settings.chat_run_timeout_seconds, 60)
        self.assertEqual(settings.groq_model, "openai/gpt-oss-120b")

    def test_groq_model_has_a_current_production_default_and_is_configurable(self) -> None:
        self.assertEqual(
            ProviderIOSettings.from_environment({}).groq_model,
            DEFAULT_GROQ_MODEL,
        )
        self.assertEqual(
            ProviderIOSettings.from_environment(
                {"GROQ_MODEL": "  openai/gpt-oss-20b  "}
            ).groq_model,
            "openai/gpt-oss-20b",
        )

    def test_invalid_provider_limits_fail_at_startup(self) -> None:
        invalid_environments = (
            {"AUDIO_MAX_BYTES": "0"},
            {"AUDIO_MAX_BYTES": "many"},
            {"SPEECH_TIMEOUT_SECONDS": "0"},
            {"MODEL_TIMEOUT_SECONDS": "forever"},
            {"FIRESTORE_TIMEOUT_SECONDS": "121"},
            {"CHAT_RUN_TIMEOUT_SECONDS": "301"},
            {"GROQ_MODEL": " "},
            {"GROQ_MODEL": "invalid model name"},
        )
        for environment in invalid_environments:
            with self.subTest(environment=environment):
                with self.assertRaises(RuntimeError):
                    ProviderIOSettings.from_environment(environment)


if __name__ == "__main__":
    unittest.main()
