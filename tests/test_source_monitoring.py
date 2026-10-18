import hashlib
import unittest

from source_monitoring import (
    ArtifactVerification,
    InvalidReviewTransition,
    SourceReviewStore,
    validate_official_source_url,
    verify_artifact_documents,
)


class SourceMonitoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SourceReviewStore.in_memory()

    def tearDown(self) -> None:
        self.store.close()

    def observe(self, content: bytes = b"Benefit amount: 1000\n"):
        return self.store.observe(
            source_id="scheme-one",
            source_url="https://department.gov.in/schemes/one",
            content=content,
            observer_id="monitor-job",
        )

    def test_only_approved_official_https_sources_are_accepted(self) -> None:
        self.assertEqual(
            validate_official_source_url("https://department.gov.in/scheme"),
            "https://department.gov.in/scheme",
        )
        for url in (
            "http://department.gov.in/scheme",
            "https://example.com/scheme",
            "https://user:password@department.gov.in/scheme",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_official_source_url(url)

    def test_observation_is_idempotent_and_records_a_bounded_diff(self) -> None:
        first = self.observe()
        repeated = self.observe()

        self.assertTrue(first.changed)
        self.assertEqual(first.proposal_id, repeated.proposal_id)
        self.assertEqual(first.status, "pending")
        self.assertGreater(first.added_lines, 0)
        self.assertLessEqual(len(first.diff_lines), 200)

    def test_review_publication_and_activation_are_strictly_gated(self) -> None:
        proposal = self.observe()
        assert proposal.proposal_id is not None
        artifacts = ArtifactVerification(
            canonical_sha256="a" * 64,
            index_version="v2-example",
            document_count=10,
        )

        with self.assertRaises(InvalidReviewTransition):
            self.store.record_publication(
                proposal.proposal_id,
                artifacts=artifacts,
                actor_id="publisher",
            )
        self.store.review(
            proposal.proposal_id,
            decision="approve",
            reviewer_id="reviewer-1",
            reason="Compared against the official notice.",
        )
        self.store.record_publication(
            proposal.proposal_id,
            artifacts=artifacts,
            actor_id="publisher",
        )
        with self.assertRaises(InvalidReviewTransition):
            self.store.approve_activation(
                proposal.proposal_id,
                reviewer_id="reviewer-2",
                canary_report={"passed": False},
            )
        self.store.approve_activation(
            proposal.proposal_id,
            reviewer_id="reviewer-2",
            canary_report={"passed": True, "recall_at_10": 1.0},
        )

        self.assertEqual(self.store.proposal(proposal.proposal_id)["status"], "activated")
        self.assertEqual(
            [event["action"] for event in self.store.audit_events(proposal.proposal_id)],
            ["observed", "approved", "published", "activation_approved"],
        )

        unchanged = self.observe()
        self.assertFalse(unchanged.changed)
        self.assertEqual(unchanged.status, "unchanged")

    def test_rejected_proposal_cannot_be_published(self) -> None:
        proposal = self.observe()
        assert proposal.proposal_id is not None
        self.store.review(
            proposal.proposal_id,
            decision="reject",
            reviewer_id="reviewer-1",
            reason="The page was incomplete.",
        )

        with self.assertRaises(InvalidReviewTransition):
            self.store.record_publication(
                proposal.proposal_id,
                artifacts=ArtifactVerification("a" * 64, "v2-example", 1),
                actor_id="publisher",
            )

    def test_artifact_verification_checks_hash_and_complete_manifest(self) -> None:
        canonical = b'{"records": []}\n'
        canonical_hash = hashlib.sha256(canonical).hexdigest()
        verified = verify_artifact_documents(
            canonical,
            {
                "status": "complete",
                "canonical_file_sha256": canonical_hash,
                "index_version": "v2-example",
                "document_count": 12,
            },
        )

        self.assertEqual(verified.canonical_sha256, canonical_hash)
        with self.assertRaises(ValueError):
            verify_artifact_documents(
                canonical,
                {
                    "status": "complete",
                    "canonical_file_sha256": "0" * 64,
                    "index_version": "v2-example",
                    "document_count": 12,
                },
            )


if __name__ == "__main__":
    unittest.main()
