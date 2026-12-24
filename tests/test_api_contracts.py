import json
import unittest
from dataclasses import dataclass

from pydantic import ValidationError

from before_you_apply import build_before_you_apply
from api_contracts import (
    AnonymousSessionRequest,
    application_result,
    before_you_apply_result,
    ChatRequest,
    StorageConsent,
    SupportedLocale,
    encode_sse,
    final_response_text,
    eligibility_result,
    locale_instruction,
    localized_error,
    localized_status,
    retrieval_sources,
)


@dataclass
class FakeMessage:
    type: str
    content: object


class BeforeYouApplyContractTests(unittest.TestCase):
    def test_a_built_card_passes_and_a_malformed_one_is_dropped(self) -> None:
        card = build_before_you_apply(
            [{"scheme_id": "s1", "scheme_name": "S", "myscheme_url": "javascript:alert(1)",
              "section": "exclusions", "supporting_text": "Government employees are not eligible."}],
            ["Income certificate"],
        )
        result = before_you_apply_result(card)
        self.assertEqual(result["cannot_apply"][0]["quote"], "Government employees are not eligible.")
        self.assertEqual(result["documents"], ["Income certificate"])
        self.assertIsNone(result["myscheme_url"])
        for broken in (
            None,
            {**card, "deadlines": None},
            {**card, "cannot_apply": [{"quote": "x" * 301, "section": "exclusions"}]},
            {**card, "cannot_apply": card["cannot_apply"] * 6},
            {**card, "documents": ["d"] * 26},
        ):
            self.assertIsNone(before_you_apply_result(broken))


class ChatRequestContractTests(unittest.TestCase):
    conversation_id = "a" * 43

    def test_every_client_locale_is_accepted_and_normalized(self) -> None:
        for locale in SupportedLocale:
            with self.subTest(locale=locale):
                request = ChatRequest.model_validate(
                    {
                        "message": "  hello\u0000   world  ",
                        "conversation_id": self.conversation_id,
                        "request_id": "request-id-123456",
                        "locale": locale.value,
                    }
                )
                self.assertEqual(request.message, "hello world")
                self.assertEqual(request.locale, locale)

    def test_unknown_locale_extra_fields_and_client_ids_fail_safely(self) -> None:
        invalid_requests = (
            {
                "message": "hello",
                "conversation_id": self.conversation_id,
                "request_id": "request-id-123456",
                "locale": "fr-FR",
            },
            {
                "message": "hello",
                "conversation_id": self.conversation_id,
                "request_id": "request-id-123456",
                "locale": "en-IN",
                "language": "English",
            },
            {
                "message": "hello",
                "conversation_id": "12345",
                "request_id": "request-id-123456",
                "locale": "en-IN",
            },
        )
        for payload in invalid_requests:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    ChatRequest.model_validate(payload)

    def test_blank_message_after_normalization_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest.model_validate(
                {
                    "message": " \u0000\n\t ",
                    "conversation_id": self.conversation_id,
                    "request_id": "request-id-123456",
                    "locale": "en-IN",
                }
            )

    def test_locale_controls_instruction_status_and_error_text(self) -> None:
        hindi_instruction = locale_instruction(SupportedLocale.HINDI)

        self.assertIn("Hindi", hindi_instruction)
        self.assertIn("hi-IN", hindi_instruction)
        self.assertNotEqual(
            localized_status(SupportedLocale.HINDI),
            localized_status(SupportedLocale.ENGLISH),
        )
        self.assertNotEqual(
            localized_error(SupportedLocale.HINDI),
            localized_error(SupportedLocale.ENGLISH),
        )

    def test_storage_consent_defaults_to_short_lived_session_storage(self) -> None:
        request = AnonymousSessionRequest.model_validate({})

        self.assertEqual(request.storage_consent, StorageConsent.SESSION_ONLY)
        self.assertIsNone(request.retention_days)

    def test_persistent_retention_is_explicit_and_bounded(self) -> None:
        request = AnonymousSessionRequest.model_validate(
            {"storage_consent": "persistent", "retention_days": 30}
        )
        self.assertEqual(request.storage_consent, StorageConsent.PERSISTENT)
        self.assertEqual(request.retention_days, 30)

        for payload in (
            {"storage_consent": "session_only", "retention_days": 30},
            {"storage_consent": "persistent", "retention_days": 366},
            {"storage_consent": "forever"},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    AnonymousSessionRequest.model_validate(payload)


class StreamingContractTests(unittest.TestCase):
    def test_sse_event_is_typed_and_json_encoded(self) -> None:
        encoded = encode_sse("token", {"text": "line one\nline two"})
        event_line, data_line, terminator = encoded.split("\n", 2)

        self.assertEqual(event_line, "event: token")
        self.assertEqual(json.loads(data_line.removeprefix("data: "))["text"], "line one\nline two")
        self.assertEqual(terminator, "\n")

        with self.assertRaises(ValueError):
            encode_sse("unknown", {})  # type: ignore[arg-type]

    def test_final_response_uses_only_the_last_ai_message(self) -> None:
        result = {
            "messages": [
                FakeMessage("ai", "intermediate"),
                FakeMessage("tool", "{}"),
                FakeMessage(
                    "ai",
                    [
                        {"type": "text", "text": "final "},
                        {"type": "text", "text": "answer"},
                    ],
                ),
            ]
        }

        self.assertEqual(final_response_text(result), "final answer")

    def test_sources_are_extracted_from_tool_evidence_and_deduplicated(self) -> None:
        evidence = {
            "scheme_id": "scheme-1",
            "scheme_name": "Scheme One",
            "section": "benefits",
            "supporting_text": "The published benefit text.",
            "source_url": "https://example.gov/scheme-one",
            "last_verified_at": "2026-10-18T00:00:00+00:00",
            "publication_status": "active",
            "source_status": "verified",
        }
        tool_payload = json.dumps({"evidence": [evidence, evidence]})
        result = {
            "evidence": [evidence],
            "messages": [
                FakeMessage("tool", tool_payload),
                FakeMessage("tool", "not-json"),
                FakeMessage("ai", "answer"),
            ]
        }

        sources = retrieval_sources(result)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["scheme_id"], "scheme-1")
        self.assertEqual(sources[0]["section"], "benefits")

    def test_eligibility_result_accepts_only_bounded_typed_assessments(self) -> None:
        assessment = {
            "level": "possible",
            "criteria": [{"status": "met"}, {"status": "unknown"}],
            "next_question": None,
        }

        self.assertEqual(
            eligibility_result({"eligibility_assessment": assessment}),
            assessment,
        )
        self.assertIsNone(
            eligibility_result(
                {"eligibility_assessment": {"level": "officially_eligible", "criteria": []}}
            )
        )

    def test_long_assessments_are_trimmed_with_checkable_criteria_first(self) -> None:
        manual = [{"fact_key": None, "operator": "manual_review"} for _ in range(120)]
        exclusion = {"fact_key": None, "operator": "exclusion"}
        checkable = {"fact_key": "age_years", "operator": "gte"}

        trimmed = eligibility_result({"eligibility_assessment": {
            "level": "unknown", "criteria": [*manual, exclusion, checkable],
        }})

        self.assertEqual(len(trimmed["criteria"]), 100)
        self.assertEqual(trimmed["criteria"][:2], [checkable, exclusion])

    def test_sources_carry_only_web_reference_urls(self) -> None:
        for value, expected in (
            ("https://example.gov.in/a", "https://example.gov.in/a"),
            ("javascript:alert(1)", None),
            (None, None),
        ):
            with self.subTest(value=value):
                sources = retrieval_sources({"evidence": [{
                    "scheme_id": "s", "section": "benefits",
                    "supporting_text": "Text.", "reference_url": value, "myscheme_url": value,
                }]})
                self.assertEqual(sources[0]["reference_url"], expected)
                self.assertEqual(sources[0]["myscheme_url"], expected)

    def test_sources_saved_without_link_keys_still_load(self) -> None:
        sources = retrieval_sources({"evidence": [{
            "scheme_id": "s", "section": "benefits", "supporting_text": "Text.",
        }]})

        self.assertIsNone(sources[0]["myscheme_url"])
        self.assertIsNone(sources[0]["reference_url"])

    def test_application_result_allows_only_guidance_checklists(self) -> None:
        assistance = {
            "checklist": {
                "submission_mode": "guidance_only",
                "items": [{"item_id": "one", "status": "pending"}],
            },
            "action_blocked": False,
        }

        self.assertEqual(
            application_result({"application_assistance": assistance}),
            assistance,
        )
        unsafe = {
            **assistance,
            "checklist": {"submission_mode": "automatic", "items": []},
        }
        self.assertIsNone(application_result({"application_assistance": unsafe}))


if __name__ == "__main__":
    unittest.main()
