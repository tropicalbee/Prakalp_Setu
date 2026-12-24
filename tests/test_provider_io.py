import asyncio
import json
import unittest

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from provider_io import (
    DEFAULT_GROQ_MODEL,
    ModelChain,
    ModelProviderError,
    OpenAICompatibleModel,
    ProviderIOSettings,
    chain_models,
    http_model,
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
                "CHAT_RUN_TIMEOUT_SECONDS": "60",
                "GROQ_MODEL": "openai/gpt-oss-120b",
            }
        )

        self.assertEqual(settings.audio_max_bytes, 1_048_576)
        self.assertEqual(settings.speech_timeout_seconds, 12.5)
        self.assertEqual(settings.model_timeout_seconds, 20)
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

    def test_backup_model_is_off_unless_named(self) -> None:
        for environment in ({}, {"GROQ_FALLBACK_MODEL": "  "}):
            self.assertIsNone(ProviderIOSettings.from_environment(environment).groq_fallback_model)
        self.assertEqual(
            ProviderIOSettings.from_environment(
                {"GROQ_FALLBACK_MODEL": " openai/gpt-oss-20b "}
            ).groq_fallback_model,
            "openai/gpt-oss-20b",
        )
        with self.assertRaises(RuntimeError):
            ProviderIOSettings.from_environment({"GROQ_FALLBACK_MODEL": "two words"})

    def test_invalid_provider_limits_fail_at_startup(self) -> None:
        invalid_environments = (
            {"AUDIO_MAX_BYTES": "0"},
            {"AUDIO_MAX_BYTES": "many"},
            {"SPEECH_TIMEOUT_SECONDS": "0"},
            {"MODEL_TIMEOUT_SECONDS": "forever"},
            {"CHAT_RUN_TIMEOUT_SECONDS": "301"},
            {"GROQ_MODEL": " "},
            {"GROQ_MODEL": "invalid model name"},
        )
        for environment in invalid_environments:
            with self.subTest(environment=environment):
                with self.assertRaises(RuntimeError):
                    ProviderIOSettings.from_environment(environment)


class FakeModel:
    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return AIMessage(content=outcome)


def failure(status: int | None = None, retry_after: str | None = None) -> ModelProviderError:
    return ModelProviderError("fake", "failed", status_code=status, retry_after=retry_after)


class ModelChainTests(unittest.IsolatedAsyncioTestCase):
    async def test_providers_are_tried_in_order_until_one_answers(self) -> None:
        for first in (failure(500), failure(408), failure(), TimeoutError(), ""):
            with self.subTest(first=first):
                models = [FakeModel(first), FakeModel("second"), FakeModel("third")]
                chain = ModelChain(list(zip(("nvidia", "gemini", "groq"), models)))

                self.assertEqual((await chain.ainvoke([])).content, "second")

                self.assertEqual([model.calls for model in models], [1, 1, 0])
                self.assertEqual(chain.last_provider, "gemini")

    async def test_a_hanging_provider_is_abandoned_after_the_attempt_timeout(self) -> None:
        class Hanging:
            async def ainvoke(self, messages):
                await asyncio.sleep(5)

        chain = ModelChain([("nvidia", Hanging()), ("groq", FakeModel("ok"))], attempt_timeout=0.01)

        self.assertEqual((await chain.ainvoke([])).content, "ok")

    async def test_only_the_last_usable_provider_gets_the_long_limit(self) -> None:
        class Slow:
            async def ainvoke(self, messages):
                await asyncio.sleep(0.05)
                return AIMessage(content="slow")

        options = {"attempt_timeout": 0.01, "last_timeout": 5}
        chain = ModelChain([("nvidia", Slow()), ("gemini", FakeModel(failure(500)))], **options)
        with self.assertRaises(ModelProviderError):
            await chain.ainvoke([])

        rests = {("gemini", None): (float("inf"), failure(429))}
        chain = ModelChain([("nvidia", Slow()), ("gemini", FakeModel("ok"))], rests=rests, **options)
        self.assertEqual((await chain.ainvoke([])).content, "slow")

    async def test_timeouts_and_network_errors_rest_a_provider_for_both_chains(self) -> None:
        class APITimeoutError(Exception):
            pass

        unreachable = ModelProviderError("nvidia", "timeout", unreachable=True)
        for error in (TimeoutError(), unreachable, APITimeoutError()):
            with self.subTest(error=error):
                now = [0.0]
                rests: dict = {}
                options = {"rests": rests, "clock": lambda: now[0]}
                router_first, answer_first = FakeModel(error), FakeModel("back")
                router = ModelChain([("nvidia", router_first), ("groq", FakeModel("r"))], **options)
                answer = ModelChain([("nvidia", answer_first), ("groq", FakeModel("a"))], **options)

                await router.ainvoke([])
                now[0] = 29
                self.assertEqual((await answer.ainvoke([])).content, "a")
                self.assertEqual(answer_first.calls, 0)
                now[0] = 30
                self.assertEqual((await answer.ainvoke([])).content, "back")

    async def test_a_missing_model_rests_by_model_name_and_refusals_by_provider(self) -> None:
        cases = ((404, "other", 1), (410, "other", 1), (410, "same", 0), (401, "other", 0), (429, "other", 0))
        for status, answer_model, answer_calls in cases:
            with self.subTest(status=status, answer_model=answer_model):
                rests: dict = {}
                first = FakeModel("first")
                router = ModelChain(
                    [("nvidia", FakeModel(failure(status))), ("groq", FakeModel("r"))],
                    rests=rests, model_ids={"nvidia": "same"},
                )
                answer = ModelChain(
                    [("nvidia", first), ("groq", FakeModel("a"))],
                    rests=rests, model_ids={"nvidia": answer_model},
                )

                await router.ainvoke([])
                await answer.ainvoke([])

                self.assertEqual(first.calls, answer_calls)

    async def test_when_every_provider_rests_the_one_due_first_is_tried(self) -> None:
        models = [FakeModel("nvidia"), FakeModel("gemini")]
        rests = {("nvidia", None): (90.0, failure(429)), ("gemini", None): (30.0, failure(429))}
        chain = ModelChain(
            list(zip(("nvidia", "gemini"), models)), rests=rests, clock=lambda: 0.0,
        )

        self.assertEqual((await chain.ainvoke([])).content, "gemini")
        self.assertEqual([model.calls for model in models], [0, 1])

    async def test_refused_and_limited_providers_are_skipped_for_a_bounded_time(self) -> None:
        cases = (
            (429, "30", 30), (429, None, 60), (429, "9999", 600),
            (401, None, 600), (403, None, 600), (404, "1", 600), (410, None, 600), (500, "600", 30), (503, None, 30),
        )
        for status, retry_after, skipped_for in cases:
            with self.subTest(status=status, retry_after=retry_after):
                now = [0.0]
                first = FakeModel(failure(status, retry_after), "back")
                chain = ModelChain(
                    [("nvidia", first), ("groq", FakeModel("ok"))], clock=lambda: now[0],
                )
                await chain.ainvoke([])
                if skipped_for:
                    now[0] = skipped_for - 1
                    self.assertEqual((await chain.ainvoke([])).content, "ok")
                    self.assertEqual(first.calls, 1)
                now[0] = skipped_for
                self.assertEqual((await chain.ainvoke([])).content, "back")

    async def test_providers_resting_after_a_passing_fault_are_the_last_resort(self) -> None:
        timeout = ModelProviderError("nvidia", "timeout", unreachable=True)
        for rest_error, rescued in ((timeout, True), (failure(503), True), (failure(429), False), (failure(401), False)):
            with self.subTest(error=str(rest_error), status=rest_error.status_code):
                resting = FakeModel("rescued")
                chain = ModelChain(
                    [("nvidia", resting), ("groq", FakeModel(failure(429)))],
                    rests={("nvidia", None): (90.0, rest_error)}, clock=lambda: 0.0,
                )
                if rescued:
                    self.assertEqual((await chain.ainvoke([])).content, "rescued")
                else:
                    with self.assertRaises(ModelProviderError):
                        await chain.ainvoke([])
                self.assertEqual(resting.calls, int(rescued))

    async def test_the_last_error_is_raised_when_every_provider_fails(self) -> None:
        last = failure(429, "120")
        models = [FakeModel(failure(401)), FakeModel(last)]
        chain = ModelChain(list(zip(("nvidia", "groq"), models)))

        with self.assertRaises(ModelProviderError) as raised:
            await chain.ainvoke([])
        self.assertIs(raised.exception, last)
        # Both are resting now, and the one due back first is still asked.
        with self.assertRaises(ModelProviderError):
            await chain.ainvoke([])
        self.assertEqual([model.calls for model in models], [1, 2])

    async def test_one_model_is_not_wrapped(self) -> None:
        model = FakeModel("ok")

        self.assertIs(chain_models([("groq", model)], attempt_timeout=1), model)


class OpenAICompatibleModelTests(unittest.IsolatedAsyncioTestCase):
    async def _call(self, handler, *, json_mode: bool = False) -> AIMessage:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            model = OpenAICompatibleModel(
                "nvidia",
                base_url="https://example.test/v1",
                api_key="secret-key",
                model="openai/gpt-oss-120b",
                max_tokens=400,
                json_mode=json_mode,
                http_client=http_client,
            )
            return await model.ainvoke(
                [SystemMessage(content="rules"), HumanMessage(content="private question")]
            )

    async def test_request_follows_the_chat_completions_protocol(self) -> None:
        for json_mode in (False, True):
            def handler(request: httpx.Request) -> httpx.Response:
                self.assertEqual(str(request.url), "https://example.test/v1/chat/completions")
                self.assertEqual(request.headers["Authorization"], "Bearer secret-key")
                body = json.loads(request.content)
                self.assertEqual((body["temperature"], body["max_tokens"]), (0, 400))
                self.assertEqual([item["role"] for item in body["messages"]], ["system", "user"])
                self.assertEqual(
                    body.get("response_format"), {"type": "json_object"} if json_mode else None,
                )
                return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

            self.assertEqual((await self._call(handler, json_mode=json_mode)).content, "answer")

    async def test_thinking_is_turned_off_only_for_nvidia_nemotron_models(self) -> None:
        cases = (
            ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b", {"enable_thinking": False}),
            ("nvidia", "openai/gpt-oss-120b", None),
            ("gemini", "nvidia/nemotron-3.5-super-vl-120b-a12b", None),
        )
        for provider, name, expected in cases:
            with self.subTest(provider=provider, model=name):
                def handler(request: httpx.Request) -> httpx.Response:
                    self.assertEqual(json.loads(request.content).get("chat_template_kwargs"), expected)
                    return httpx.Response(200, json={"choices": [{"message": {"content": "a"}}]})

                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                    model = OpenAICompatibleModel(
                        provider, base_url="https://example.test/v1", api_key="k", model=name,
                        max_tokens=1, http_client=http_client,
                    )
                    await model.ainvoke([HumanMessage(content="hi")])

    async def test_errors_carry_the_status_and_wait_but_no_secrets(self) -> None:
        def limited(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, headers={"Retry-After": "7"}, text="private body secret-key")

        def broken(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("secret-key private question", request=request)

        def empty(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

        def malformed(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="private body")

        for handler, status in ((limited, 429), (broken, None), (empty, None), (malformed, None)):
            with self.subTest(handler=handler.__name__):
                with self.assertRaises(ModelProviderError) as raised:
                    await self._call(handler)
                error = raised.exception
                self.assertEqual(error.status_code, status)
                for secret in ("secret-key", "private"):
                    self.assertNotIn(secret, str(error))
                self.assertTrue(error.__suppress_context__ or error.__context__ is None)
                if status == 429:
                    self.assertEqual(error.response.headers.get("retry-after"), "7")


class ProviderSelectionTests(unittest.TestCase):
    keys = {"NVIDIA_API_KEY": "nv-secret", "GOOGLE_API_KEY": "gm-secret", "GROQ_API_KEY": "gq-secret"}

    def test_providers_are_ordered_and_those_without_a_key_are_skipped(self) -> None:
        from_environment = ProviderIOSettings.from_environment
        self.assertEqual(from_environment(self.keys).active_providers(), ("nvidia", "gemini", "groq"))
        self.assertEqual(from_environment({"GROQ_API_KEY": "k"}).active_providers(), ("groq",))
        ordered = from_environment({**self.keys, "MODEL_PROVIDERS": " Groq, gemini "})
        self.assertEqual(ordered.active_providers(), ("groq", "gemini"))
        with self.assertRaises(RuntimeError):
            from_environment({**self.keys, "MODEL_PROVIDERS": "groq,openai"})
        with self.assertRaises(RuntimeError):
            from_environment({}).active_providers()

    def test_models_and_bases_have_defaults_and_keys_stay_hidden(self) -> None:
        settings = ProviderIOSettings.from_environment(self.keys)

        self.assertEqual(settings.models_for("nvidia"), ("nvidia/nemotron-3.5-super-vl-120b-a12b",) * 2)
        self.assertEqual(settings.models_for("gemini"), ("gemini-3.5-flash-lite",) * 2)
        model = http_model(settings, "gemini", "m", max_tokens=1, json_mode=False)
        described = repr(settings) + repr(model) + json.dumps(settings.describe_providers())
        self.assertNotIn("secret", described)
        self.assertEqual(
            [item["key_configured"] for item in settings.describe_providers()], [True] * 3,
        )
        with self.assertRaises(RuntimeError) as raised:
            ProviderIOSettings.from_environment({"NVIDIA_API_KEY": "two words"})
        self.assertNotIn("two words", str(raised.exception))

    def test_base_urls_must_be_https_or_local(self) -> None:
        for base in ("https://proxy.example/v1/", "http://127.0.0.1:8787/v1", "http://localhost/v1"):
            settings = ProviderIOSettings.from_environment({"NVIDIA_API_BASE": base})
            self.assertEqual(settings.nvidia_api_base, base.rstrip("/"))
        for base in ("http://example.com/v1", "ftp://localhost", "https://", "http://localhost.evil.com",
                     "https://host:port", "example.com"):
            with self.subTest(base=base), self.assertRaises(RuntimeError):
                ProviderIOSettings.from_environment({"GEMINI_API_BASE": base})


if __name__ == "__main__":
    unittest.main()
