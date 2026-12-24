import unittest

from privacy import PrivacySettings, redact_sensitive_text


class RedactionTests(unittest.TestCase):
    def test_high_risk_identifiers_are_redacted_before_provider_or_storage_use(self) -> None:
        result = redact_sensitive_text(
            "Aadhaar 1234 5678 9012, phone +91 98765 43210, "
            "email citizen@example.com, PAN ABCDE1234F, "
            "and bank account number 123456789012345."
        )

        self.assertNotIn("1234 5678 9012", result.text)
        self.assertNotIn("98765 43210", result.text)
        self.assertNotIn("citizen@example.com", result.text)
        self.assertNotIn("ABCDE1234F", result.text)
        self.assertNotIn("123456789012345", result.text)
        self.assertEqual(
            set(result.redacted_categories),
            {"aadhaar", "phone", "email", "pan", "bank_account"},
        )

    def test_eligibility_facts_are_not_over_redacted(self) -> None:
        message = "I am 62 years old and my annual income is 120000 rupees."

        result = redact_sensitive_text(message)

        self.assertEqual(result.text, message)
        self.assertEqual(result.redacted_categories, ())


    def test_voter_id_and_spaced_mobile_numbers_are_redacted(self) -> None:
        for number in (
            "9876 543210",
            "98765-43210",
            "+91 98 7654 3210",
            "\u096f\u096e\u096d\u096c\u096b \u096a\u0969\u0968\u0967\u0966",
            "\u09ef\u09ee\u09ed\u09ec\u09eb\u09ea\u09e9\u09e8\u09e7\u09e6",
        ):
            with self.subTest(number=number.encode("unicode_escape")):
                result = redact_sensitive_text(f"call {number} today")
                self.assertEqual(result.text, "call [PHONE REDACTED] today")

        result = redact_sensitive_text("voter id abc1234567.")
        self.assertEqual(result.text, "voter id [VOTER ID REDACTED].")
        self.assertEqual(result.redacted_categories, ("voter_id",))

    def test_amounts_are_not_mistaken_for_identifiers(self) -> None:
        for message in (
            "\u20b99876543210",
            "Rs 9876543210",
            "income 987654321098",
            "INR1500000",
            "code XABC1234567",
        ):
            with self.subTest(message=message.encode("unicode_escape")):
                self.assertEqual(redact_sensitive_text(message).text, message)


    def test_income_ranges_are_kept_while_mobile_numbers_are_redacted(self) -> None:
        for message in ("income 60000-80000", "between 75000 90000 a year"):
            with self.subTest(message=message):
                self.assertEqual(redact_sensitive_text(message).text, message)

        self.assertEqual(redact_sensitive_text("98765-43210").text, "[PHONE REDACTED]")


class PrivacySettingsTests(unittest.TestCase):
    def test_retention_settings_are_bounded_and_configurable(self) -> None:
        settings = PrivacySettings.from_environment(
            {
                "SESSION_RETENTION_HOURS": "12",
                "MAX_RETENTION_DAYS": "90",
                "DEFAULT_PERSISTENT_RETENTION_DAYS": "20",
            }
        )

        self.assertEqual(settings.session_retention_hours, 12)
        self.assertEqual(settings.max_retention_days, 90)
        self.assertEqual(settings.default_persistent_retention_days, 20)

    def test_invalid_retention_settings_fail_closed(self) -> None:
        invalid_environments = (
            {"SESSION_RETENTION_HOURS": "0"},
            {"MAX_RETENTION_DAYS": "366"},
            {
                "MAX_RETENTION_DAYS": "10",
                "DEFAULT_PERSISTENT_RETENTION_DAYS": "30",
            },
        )
        for environment in invalid_environments:
            with self.subTest(environment=environment):
                with self.assertRaises(RuntimeError):
                    PrivacySettings.from_environment(environment)


if __name__ == "__main__":
    unittest.main()
