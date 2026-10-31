import unittest

from session_security import (
    DEFAULT_CORS_ORIGINS,
    SessionAuthenticationError,
    SessionSigner,
    configured_cors_origins,
)


class SessionSignerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 1_800_000_000
        self.signer = SessionSigner(
            b"a" * 32,
            ttl_seconds=300,
            clock=lambda: self.now,
        )

    def test_issued_session_uses_opaque_server_generated_identifiers(self) -> None:
        first = self.signer.issue()
        second = self.signer.issue()

        self.assertNotEqual(first.identity.owner_id, second.identity.owner_id)
        self.assertNotEqual(
            first.identity.conversation_id,
            second.identity.conversation_id,
        )
        self.assertGreaterEqual(len(first.identity.owner_id), 32)
        self.assertGreaterEqual(len(first.identity.conversation_id), 32)
        self.assertEqual(self.signer.verify(first.token), first.identity)

    def test_tampered_token_is_rejected(self) -> None:
        issued = self.signer.issue()
        version, payload, signature = issued.token.split(".")
        replacement = "A" if payload[-1] != "A" else "B"
        tampered = f"{version}.{payload[:-1]}{replacement}.{signature}"

        with self.assertRaises(SessionAuthenticationError):
            self.signer.verify(tampered)

    def test_malformed_resume_credentials_fail_as_authentication_errors(self) -> None:
        for token in ("resume-v1.বাংলা.value", "x" * 2049, "invalid"):
            with self.subTest(token_length=len(token)):
                with self.assertRaises(SessionAuthenticationError):
                    self.signer.verify_resume(token)

    def test_token_signed_by_another_server_is_rejected(self) -> None:
        issued = self.signer.issue()
        another_signer = SessionSigner(
            b"b" * 32,
            ttl_seconds=300,
            clock=lambda: self.now,
        )

        with self.assertRaises(SessionAuthenticationError):
            another_signer.verify(issued.token)

    def test_expired_token_is_rejected(self) -> None:
        issued = self.signer.issue()
        self.now = issued.identity.expires_at

        with self.assertRaisesRegex(SessionAuthenticationError, "expired"):
            self.signer.verify(issued.token)

    def test_bearer_header_is_required(self) -> None:
        issued = self.signer.issue()

        self.assertEqual(
            self.signer.authenticate_header(f"Bearer {issued.token}"),
            issued.identity,
        )
        for malformed in (None, "", issued.token, "Basic value", "Bearer"):
            with self.subTest(malformed=malformed):
                with self.assertRaises(SessionAuthenticationError):
                    self.signer.authenticate_header(malformed)

    def test_cross_session_conversation_access_is_rejected(self) -> None:
        first = self.signer.issue()
        second = self.signer.issue()

        self.signer.authorize_conversation(
            first.identity,
            first.identity.conversation_id,
        )
        with self.assertRaisesRegex(SessionAuthenticationError, "access denied"):
            self.signer.authorize_conversation(
                first.identity,
                second.identity.conversation_id,
            )

    def test_production_requires_a_configured_signing_key(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "SESSION_SIGNING_KEY"):
            SessionSigner.from_environment({"APP_ENV": "production"})

    def test_development_can_use_an_ephemeral_signing_key(self) -> None:
        signer = SessionSigner.from_environment({"APP_ENV": "development"})

        self.assertFalse(signer.persistent_key)
        issued = signer.issue()
        self.assertEqual(signer.verify(issued.token), issued.identity)

    def test_short_configured_signing_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 32 bytes"):
            SessionSigner.from_environment({"SESSION_SIGNING_KEY": "too-short"})

    def test_resume_survives_access_expiry_but_cannot_authorize_chat(self) -> None:
        issued = self.signer.issue()
        resume = self.signer.issue_resume(issued.identity, expires_at=self.now + 3600)
        with self.assertRaises(SessionAuthenticationError):
            self.signer.verify(resume.token)
        with self.assertRaises(SessionAuthenticationError):
            self.signer.verify_resume(issued.token)

        self.now += 301
        with self.assertRaises(SessionAuthenticationError):
            self.signer.verify(issued.token)
        identity = self.signer.verify_resume(resume.token)
        renewed = self.signer.renew(identity, not_after=resume.identity.expires_at)
        self.assertEqual(renewed.identity.owner_id, issued.identity.owner_id)
        self.assertEqual(renewed.identity.conversation_id, issued.identity.conversation_id)
        self.assertEqual(self.signer.verify(renewed.token), renewed.identity)

    def test_resume_and_renewal_never_extend_conversation_retention(self) -> None:
        issued = self.signer.issue()
        resume = self.signer.issue_resume(issued.identity, expires_at=self.now + 100)
        renewed = self.signer.renew(issued.identity, not_after=self.now + 100)
        self.assertEqual(renewed.identity.expires_at, self.now + 100)
        self.now += 100
        with self.assertRaises(SessionAuthenticationError):
            self.signer.verify_resume(resume.token)

    def test_development_key_factory_restores_the_same_signer(self) -> None:
        first = SessionSigner.from_environment({}, development_key_factory=lambda: b"p" * 32)
        second = SessionSigner.from_environment({}, development_key_factory=lambda: b"p" * 32)
        self.assertTrue(first.persistent_key)
        issued = first.issue()
        self.assertEqual(second.verify(issued.token), issued.identity)


class CorsConfigurationTests(unittest.TestCase):
    def test_default_origins_are_local_and_explicit(self) -> None:
        self.assertEqual(configured_cors_origins({}), DEFAULT_CORS_ORIGINS)
        self.assertNotIn("*", configured_cors_origins({}))

    def test_origins_are_normalized_and_deduplicated(self) -> None:
        environment = {
            "CORS_ALLOWED_ORIGINS": (
                "https://app.example.test/, https://app.example.test, "
                "http://localhost:5173"
            )
        }

        self.assertEqual(
            configured_cors_origins(environment),
            ("https://app.example.test", "http://localhost:5173"),
        )

    def test_wildcard_and_malformed_origins_are_rejected(self) -> None:
        invalid_values = (
            "*",
            "app.example.test",
            "https://user:password@app.example.test",
            "https://app.example.test/path",
            "",
        )
        for configured_value in invalid_values:
            with self.subTest(configured_value=configured_value):
                with self.assertRaises(RuntimeError):
                    configured_cors_origins(
                        {"CORS_ALLOWED_ORIGINS": configured_value}
                    )


if __name__ == "__main__":
    unittest.main()
