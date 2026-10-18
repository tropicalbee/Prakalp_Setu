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
