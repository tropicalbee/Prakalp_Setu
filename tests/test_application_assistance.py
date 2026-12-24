import unittest

from api_contracts import SupportedLocale
from application_assistance import (
    build_application_checklist,
    prepare_application_assistance,
    resume_application_assistance,
    set_item_completed,
    update_application_progress,
)


def evidence() -> list[dict[str, object]]:
    return [
        {
            "scheme_id": "scheme-1",
            "scheme_name": "Example Grant",
            "section": "application",
            "supporting_text": (
                "Scheme Name: Example Grant\n"
                "Section: Application Process\n"
                "1. Register on the official portal.\n"
                "2. Complete the application form."
            ),
            "required_documents": ["Income certificate", "Identity proof"],
            "source_url": "https://example.gov/grant",
            "source_status": "verified",
        }
    ]


class ApplicationAssistanceTests(unittest.TestCase):
    def test_builds_stable_guidance_only_checklist(self) -> None:
        first = build_application_checklist(evidence())
        second = build_application_checklist(evidence())

        self.assertEqual(first.submission_mode, "guidance_only")
        self.assertEqual(
            [item.item_id for item in first.items],
            [item.item_id for item in second.items],
        )
        self.assertEqual(
            [item.kind for item in first.items],
            ["eligibility", "document", "document", "application_step", "application_step"],
        )

    def test_progress_update_resumes_after_rebuilding(self) -> None:
        checklist = build_application_checklist(evidence())
        updated, changed, error = update_application_progress(
            checklist,
            "Mark item 2 complete",
        )
        resumed = build_application_checklist(
            evidence(),
            existing=updated.to_dict(),
        )

        self.assertTrue(changed)
        self.assertIsNone(error)
        self.assertEqual(resumed.items[1].status, "completed")
        self.assertEqual(resumed.completed_count, 1)

    def test_progress_resumes_from_saved_checklist_without_retrieval(self) -> None:
        checklist = build_application_checklist(evidence())

        result = resume_application_assistance(
            checklist.to_dict(),
            "Mark item 2 complete",
        )

        self.assertTrue(result.progress_updated)
        self.assertEqual(result.checklist.items[1].status, "completed")

    def test_official_review_item_cannot_be_self_completed(self) -> None:
        checklist = build_application_checklist(evidence())
        updated, changed, error = update_application_progress(
            checklist,
            "Mark item 1 complete",
        )

        self.assertFalse(changed)
        self.assertEqual(updated.completed_count, 0)
        self.assertIn("official review", error or "")

    def test_eligibility_uncertainty_personalizes_the_checklist(self) -> None:
        checklist = build_application_checklist(
            evidence(),
            eligibility={
                "criteria": [
                    {
                        "status": "unknown",
                        "explanation": "Age must be at most 55.",
                        "evidence": "Applicant age must not exceed 55 years.",
                    }
                ]
            },
        )

        self.assertEqual(checklist.items[0].status, "needs_review")
        self.assertIn("Confirm eligibility", checklist.items[0].title)

    def test_external_actions_are_explicitly_blocked(self) -> None:
        result = prepare_application_assistance(
            evidence(),
            "Submit the application for me and handle the OTP",
        )

        self.assertTrue(result.action_blocked)
        self.assertIn("no submission", result.safety_boundary)

        for request in ("Apply for me", "Upload my documents", "Pay the application fee"):
            with self.subTest(request=request):
                self.assertTrue(
                    prepare_application_assistance(evidence(), request).action_blocked
                )


class LocalizationTests(unittest.TestCase):
    def test_generated_text_is_localized_and_ids_do_not_change(self) -> None:
        eligibility = {"criteria": [{
            "status": "unknown", "explanation": "x", "operator": "manual_review",
            "fact_key": None, "expected": None,
        }]}
        english = build_application_checklist(evidence(), eligibility=eligibility)
        english_boundary = prepare_application_assistance(evidence(), "").safety_boundary
        for locale in SupportedLocale:
            if locale is SupportedLocale.ENGLISH:
                continue
            with self.subTest(locale=locale):
                result = prepare_application_assistance(
                    evidence(), "Mark item 99 complete", eligibility=eligibility, locale=locale
                )
                items = result.checklist.items
                self.assertEqual(
                    [item.item_id for item in items], [item.item_id for item in english.items]
                )
                self.assertNotEqual(items[0].title, english.items[0].title)
                self.assertNotEqual(items[1].title, english.items[1].title)
                self.assertEqual(items[-1].title, english.items[-1].title)
                self.assertNotEqual(result.safety_boundary, english_boundary)
                self.assertNotEqual(result.update_error, "That checklist item number does not exist.")
                resumed = resume_application_assistance(
                    result.checklist.to_dict(), "Mark item 2 complete", locale=locale
                )
                self.assertNotEqual(resumed.safety_boundary, english_boundary)

    def test_set_item_completed_by_id(self) -> None:
        saved = build_application_checklist(evidence()).to_dict()
        review_id, document_id = saved["items"][0]["item_id"], saved["items"][1]["item_id"]
        done = set_item_completed(saved, document_id, True, locale=SupportedLocale.ENGLISH)
        self.assertTrue(done.progress_updated)
        self.assertEqual(done.checklist.completed_count, 1)
        reopened = set_item_completed(
            done.checklist.to_dict(), document_id, False, locale=SupportedLocale.ENGLISH
        )
        self.assertEqual(reopened.checklist.completed_count, 0)
        for item_id in ("missing", review_id):
            with self.subTest(item_id=item_id), self.assertRaises(ValueError):
                set_item_completed(saved, item_id, True, locale=SupportedLocale.ENGLISH)


if __name__ == "__main__":
    unittest.main()
