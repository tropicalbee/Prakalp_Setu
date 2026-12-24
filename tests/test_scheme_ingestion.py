from __future__ import annotations

import copy
import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import rebuild_db
from scheme_ingestion import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DISTANCE_METRIC,
    DEFAULT_EMBEDDING_MODEL,
    DatasetValidationError,
    PreparedIndex,
    build_chunks,
    canonical_dataset_sha256,
    documents_from_faqs,
    index_version,
    manifests_match,
    normalize_text,
    runtime_config_from_manifest,
    split_text,
    stable_chunk_id,
    validate_schemes,
    versioned_output_path,
)


def scheme_fixture(**overrides: object) -> dict[str, object]:
    scheme: dict[str, object] = {
        "scheme_id": "scheme-1",
        "slug": "scheme-one",
        "name": "Scheme One",
        "ministry": "Example Ministry",
        "states": ["Karnataka"],
        "description": "Support for eligible households.",
        "tags": ["Household"],
        "categories": ["Welfare"],
        "eligibility_criteria": "The applicant must meet the published criteria.",
        "benefits_details": "Eligible applicants receive the published benefit.",
        "exclusions": None,
        "application_process": "Apply through the official channel.",
        "faqs": None,
    }
    scheme.update(overrides)
    return scheme


def prepared_fixture() -> PreparedIndex:
    records, validation = validate_schemes([scheme_fixture()])
    chunks = build_chunks(records)
    canonical_hash = canonical_dataset_sha256(records)
    version = index_version(records)
    return PreparedIndex(
        source_path=Path("schemes.json"),
        output_path=Path("scheme_db_versions") / version,
        input_sha256="input-hash",
        canonical_sha256=canonical_hash,
        version=version,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        collection_name=DEFAULT_COLLECTION_NAME,
        distance_metric=DEFAULT_DISTANCE_METRIC,
        chunk_size=1_000,
        chunk_overlap=120,
        records=records,
        chunks=chunks,
        validation=validation,
    )


class SchemeValidationTests(unittest.TestCase):
    def test_real_source_fields_are_mapped_to_searchable_sections(self) -> None:
        records, _ = validate_schemes([scheme_fixture()])

        chunks = build_chunks(records, chunk_size=500, chunk_overlap=50)
        chunks_by_section = {chunk.metadata["section"]: chunk for chunk in chunks}

        self.assertEqual(
            set(chunks_by_section),
            {"overview", "eligibility", "benefits", "application"},
        )
        self.assertIn(
            "Support for eligible households.",
            chunks_by_section["overview"].page_content,
        )
        self.assertIn(
            "published criteria",
            chunks_by_section["eligibility"].page_content,
        )
        self.assertIn(
            "published benefit",
            chunks_by_section["benefits"].page_content,
        )
        self.assertEqual(chunks_by_section["overview"].metadata["name"], "Scheme One")
        self.assertEqual(chunks_by_section["overview"].metadata["source_url"], "")
        self.assertEqual(
            chunks_by_section["overview"].metadata["source_type"],
            "unknown",
        )
        self.assertEqual(
            chunks_by_section["overview"].metadata["source_status"],
            "unverified",
        )
        self.assertNotIn("None", "\n".join(chunk.page_content for chunk in chunks))

    def test_blank_required_fields_are_rejected(self) -> None:
        required_fields = (
            "scheme_id",
            "name",
            "description",
            "eligibility_criteria",
            "benefits_details",
        )
        for field_name in required_fields:
            for invalid_value in (None, "", "   "):
                with self.subTest(field=field_name, value=invalid_value):
                    invalid = scheme_fixture()
                    invalid[field_name] = invalid_value
                    with self.assertRaises(DatasetValidationError) as context:
                        validate_schemes([invalid])
                    self.assertIn(field_name, str(context.exception))

    def test_normalization_handles_entities_html_and_native_text(self) -> None:
        source = "  <p>योजना&nbsp;नाम &amp; details</p>\r\n<div>Next\tline</div>  "

        self.assertEqual(normalize_text(source), "योजना नाम & details\nNext line")

    def test_normalization_preserves_non_html_angle_bracket_text(self) -> None:
        source = (
            "Visit <https://www.example.gov/scheme> and keep <Application ID/Ticket No.>. "
            "Use <downloads> <br> after <space>."
        )

        normalized = normalize_text(source)

        self.assertIn("<https://www.example.gov/scheme>", normalized)
        self.assertIn("<Application ID/Ticket No.>", normalized)
        self.assertIn("<downloads>", normalized)
        self.assertIn("<space>", normalized)
        self.assertNotIn("<br>", normalized)

    def test_exact_duplicate_id_is_collapsed_and_reported(self) -> None:
        original = scheme_fixture()

        records, report = validate_schemes([original, copy.deepcopy(original)])

        self.assertEqual(len(records), 1)
        self.assertEqual(report.source_records, 2)
        self.assertEqual(report.unique_records, 1)
        self.assertEqual(report.exact_duplicate_ids, 1)

    def test_identical_cross_id_record_is_collapsed_with_an_alias(self) -> None:
        alias = scheme_fixture(scheme_id="scheme-2")

        records, report = validate_schemes([scheme_fixture(), alias])

        self.assertEqual([record.scheme_id for record in records], ["scheme-1"])
        self.assertEqual(report.unique_scheme_ids, 2)
        self.assertEqual(report.unique_records, 1)
        self.assertEqual(report.duplicate_content_groups, 1)
        self.assertEqual(report.alias_ids_collapsed, 1)
        self.assertEqual(report.alias_map, {"scheme-2": "scheme-1"})

        chunks = build_chunks(records, scheme_id_aliases=report.alias_map)
        self.assertEqual(chunks[0].metadata["alias_scheme_ids"], '["scheme-2"]')

    def test_materially_different_duplicate_name_is_retained_for_review(self) -> None:
        second = scheme_fixture(
            scheme_id="scheme-2",
            slug="scheme-two",
            description="Different published details.",
        )

        records, report = validate_schemes([scheme_fixture(), second])
        chunks = build_chunks(records)

        self.assertEqual(len(records), 2)
        self.assertEqual(report.duplicate_name_groups, 1)
        self.assertEqual(report.alias_ids_collapsed, 0)
        self.assertEqual(
            report.duplicate_names,
            (("Scheme One", ("scheme-1", "scheme-2")),),
        )
        self.assertTrue(
            all(chunk.metadata["duplicate_name_review_required"] for chunk in chunks)
        )

    def test_verified_records_require_complete_official_provenance(self) -> None:
        with self.assertRaises(DatasetValidationError) as context:
            validate_schemes(
                [scheme_fixture(validation_state="verified")]
            )

        self.assertIn("verified records require", str(context.exception))

        records, report = validate_schemes(
            [
                scheme_fixture(
                    source_url="https://example.gov/schemes/one",
                    source_type="official",
                    publication_status="active",
                    last_verified_at="2026-10-18T09:30:00+05:30",
                    validation_state="verified",
                    reviewer_id="reviewer-1",
                )
            ]
        )
        chunks = build_chunks(records)

        self.assertEqual(report.verified_records, 1)
        self.assertEqual(report.records_missing_source_url, 0)
        self.assertEqual(chunks[0].metadata["source_status"], "verified")
        self.assertEqual(
            chunks[0].metadata["source_url"],
            "https://example.gov/schemes/one",
        )

    def test_invalid_effective_date_range_is_rejected(self) -> None:
        with self.assertRaises(DatasetValidationError) as context:
            validate_schemes(
                [
                    scheme_fixture(
                        effective_from="2026-10-18",
                        effective_until="2026-10-17",
                    )
                ]
            )

        self.assertIn("effective_until", str(context.exception))

    def test_conflicting_duplicate_id_fails_closed(self) -> None:
        conflicting = scheme_fixture(name="Different Scheme Name")

        with self.assertRaises(DatasetValidationError) as context:
            validate_schemes([scheme_fixture(), conflicting])

        message = str(context.exception)
        self.assertIn("scheme-1", message)
        self.assertIn("changed fields: name", message)


class DeterminismTests(unittest.TestCase):
    def test_chunk_ids_are_stable_and_scoped(self) -> None:
        baseline = stable_chunk_id("scheme-1", "benefits", 0, "same text")

        self.assertEqual(
            baseline,
            stable_chunk_id("scheme-1", "benefits", 0, "same text"),
        )
        self.assertNotEqual(
            baseline,
            stable_chunk_id("scheme-2", "benefits", 0, "same text"),
        )
        self.assertNotEqual(
            baseline,
            stable_chunk_id("scheme-1", "eligibility", 0, "same text"),
        )
        self.assertNotEqual(
            baseline,
            stable_chunk_id("scheme-1", "benefits", 1, "same text"),
        )
        self.assertNotEqual(
            baseline,
            stable_chunk_id("scheme-1", "benefits", 0, "changed text"),
        )

    def test_dataset_digest_and_version_ignore_order_and_exact_duplicates(self) -> None:
        first = scheme_fixture()
        second = scheme_fixture(
            scheme_id="scheme-2",
            slug="scheme-two",
            name="Scheme Two",
        )
        ordered, _ = validate_schemes([first, second])
        reordered, _ = validate_schemes([second, first, copy.deepcopy(first)])

        self.assertEqual(
            canonical_dataset_sha256(ordered),
            canonical_dataset_sha256(reordered),
        )
        self.assertEqual(index_version(ordered), index_version(reordered))
        self.assertEqual(build_chunks(ordered), build_chunks(reordered))

        changed, _ = validate_schemes(
            [first, {**second, "benefits_details": "A materially changed benefit."}]
        )
        self.assertNotEqual(index_version(ordered), index_version(changed))
        self.assertNotEqual(
            index_version(ordered),
            index_version(ordered, collection_name="another-collection"),
        )

        aliased_records, alias_report = validate_schemes(
            [first, {**first, "scheme_id": "scheme-alias"}]
        )
        self.assertNotEqual(
            index_version(aliased_records),
            index_version(
                aliased_records,
                scheme_id_aliases=alias_report.scheme_id_aliases,
            ),
        )

    def test_split_text_is_deterministic_and_bounded(self) -> None:
        source = " ".join(f"word-{index}" for index in range(150))

        chunks = split_text(source, chunk_size=200, chunk_overlap=40)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 200 for chunk in chunks))
        self.assertEqual(
            chunks,
            split_text(source, chunk_size=200, chunk_overlap=40),
        )

    def test_versioned_path_never_targets_legacy_directory(self) -> None:
        output_root = Path("scheme_db_versions")

        output_path = versioned_output_path(output_root, "v1-example")

        self.assertEqual(output_path, output_root / "v1-example")
        self.assertNotEqual(output_path, Path("scheme_db"))


class ManifestAndCliTests(unittest.TestCase):
    def test_stored_document_count_opens_existing_collection_without_embedding(self) -> None:
        fake_module = ModuleType("langchain_chroma")

        class FakeCollection:
            def count(self) -> int:
                return 7

        class FakeChroma:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs
                self._collection = FakeCollection()

        fake_module.Chroma = FakeChroma
        with patch.dict("sys.modules", {"langchain_chroma": fake_module}):
            count = rebuild_db._stored_document_count(
                Path("existing-index"),
                "langchain",
            )

        self.assertEqual(count, 7)

    def test_manifest_reuse_compares_artifact_identity_not_raw_provenance(self) -> None:
        expected = prepared_fixture().manifest()
        existing = {
            **expected,
            "input_sha256": "different-raw-file-same-normalized-records",
            "source_file": "renamed-source.json",
            "built_at_utc": "2026-10-17T00:00:00+00:00",
        }

        self.assertTrue(manifests_match(existing, expected))

        existing["collection_name"] = "wrong-collection"
        self.assertFalse(manifests_match(existing, expected))

    def test_canonical_dataset_contains_normalized_records_and_aliases(self) -> None:
        first = scheme_fixture(name="  Scheme&nbsp;One  ")
        alias = {**first, "scheme_id": "scheme-2"}
        records, validation = validate_schemes([first, alias])
        prepared = prepared_fixture()
        canonical_document = json.loads(
            replace(
                prepared,
                records=records,
                validation=validation,
            ).canonical_json()
        )

        self.assertEqual(canonical_document["records"][0]["name"], "Scheme One")
        self.assertRegex(
            canonical_document["records"][0]["content_sha256"],
            r"^[0-9a-f]{64}$",
        )
        self.assertEqual(
            canonical_document["scheme_id_aliases"],
            {"scheme-2": "scheme-1"},
        )
        self.assertNotIn("source_url", first)
        self.assertIsNone(canonical_document["records"][0]["source_url"])

    def test_runtime_config_requires_a_complete_compatible_manifest(self) -> None:
        manifest = prepared_fixture().manifest()

        config = runtime_config_from_manifest(Path("versioned-index"), manifest)

        self.assertEqual(config.embedding_model, DEFAULT_EMBEDDING_MODEL)
        self.assertEqual(config.collection_name, DEFAULT_COLLECTION_NAME)
        self.assertEqual(config.distance_metric, DEFAULT_DISTANCE_METRIC)
        self.assertEqual(config.expected_document_count, manifest["document_count"])

        legacy_manifest = {
            key: value
            for key, value in manifest.items()
            if key not in {"canonical_dataset_file", "canonical_file_sha256"}
        }
        legacy_manifest["index_schema_version"] = "1"
        legacy_config = runtime_config_from_manifest(
            Path("versioned-index-v1"),
            legacy_manifest,
        )
        self.assertEqual(legacy_config.collection_name, DEFAULT_COLLECTION_NAME)

        for missing_field in (
            "canonical_dataset_file",
            "canonical_serialization",
            "canonical_file_sha256",
        ):
            with self.subTest(missing=missing_field):
                incomplete_manifest = dict(manifest)
                incomplete_manifest.pop(missing_field)
                with self.assertRaises(RuntimeError):
                    runtime_config_from_manifest(
                        Path("versioned-index-v2"),
                        incomplete_manifest,
                    )

        for field_name, invalid_value in (
            ("status", "building"),
            ("index_schema_version", "unsupported"),
            ("embedding_model", " "),
            ("collection_name", ""),
            ("distance_metric", "unknown"),
            ("document_count", 0),
        ):
            with self.subTest(field=field_name):
                invalid_manifest = {**manifest, field_name: invalid_value}
                with self.assertRaises(RuntimeError):
                    runtime_config_from_manifest(
                        Path("versioned-index"),
                        invalid_manifest,
                    )

    def test_completed_index_is_reused_only_when_document_count_matches(self) -> None:
        prepared = prepared_fixture()
        manifest = prepared.manifest()

        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "is_dir", return_value=True),
            patch.object(Path, "is_file", return_value=True),
            patch("rebuild_db._load_existing_manifest", return_value=manifest),
            patch(
                "rebuild_db.sha256_file",
                return_value=manifest["canonical_file_sha256"],
            ),
            patch(
                "rebuild_db._stored_document_count",
                return_value=len(prepared.chunks),
            ),
        ):
            self.assertTrue(rebuild_db.existing_index_is_reusable(prepared))

        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "is_dir", return_value=True),
            patch.object(Path, "is_file", return_value=True),
            patch("rebuild_db._load_existing_manifest", return_value=manifest),
            patch(
                "rebuild_db.sha256_file",
                return_value=manifest["canonical_file_sha256"],
            ),
            patch("rebuild_db._stored_document_count", return_value=0),
        ):
            with self.assertRaises(RuntimeError):
                rebuild_db.existing_index_is_reusable(prepared)

    def test_build_reservation_fails_closed_on_concurrent_target(self) -> None:
        prepared = prepared_fixture()

        with (
            patch("rebuild_db.existing_index_is_reusable", return_value=False),
            patch.object(
                Path,
                "mkdir",
                side_effect=[None, FileExistsError("already reserved")],
            ),
        ):
            with self.assertRaises(RuntimeError) as context:
                rebuild_db.build_index(prepared, batch_size=10)

        self.assertIn("another build may already be using it", str(context.exception))

    def test_interrupted_index_can_resume_only_with_expected_documents(self) -> None:
        prepared = prepared_fixture()
        expected_id = prepared.chunks[0].document_id
        fake_module = ModuleType("langchain_chroma")

        class FakeCollection:
            def get(self, **kwargs: object) -> dict[str, list[str]]:
                self.kwargs = kwargs
                return {"ids": [expected_id]}

        class FakeChroma:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs
                self._collection = FakeCollection()

        fake_module.Chroma = FakeChroma
        manifest = prepared.manifest()
        with (
            patch.object(Path, "exists", return_value=False),
            patch.object(Path, "is_file", return_value=True),
            patch(
                "rebuild_db.sha256_file",
                return_value=manifest["canonical_file_sha256"],
            ),
            patch.dict("sys.modules", {"langchain_chroma": fake_module}),
        ):
            stored_ids = rebuild_db._resumable_document_ids(prepared)

        self.assertEqual(stored_ids, {expected_id})

        class ForeignCollection:
            def get(self, **kwargs: object) -> dict[str, list[str]]:
                return {"ids": ["foreign-document"]}

        class ForeignChroma:
            def __init__(self, **kwargs: object) -> None:
                self._collection = ForeignCollection()

        fake_module.Chroma = ForeignChroma
        with (
            patch.object(Path, "exists", return_value=False),
            patch.object(Path, "is_file", return_value=True),
            patch(
                "rebuild_db.sha256_file",
                return_value=manifest["canonical_file_sha256"],
            ),
            patch.dict("sys.modules", {"langchain_chroma": fake_module}),
        ):
            with self.assertRaises(RuntimeError) as context:
                rebuild_db._resumable_document_ids(prepared)

        self.assertIn("different build", str(context.exception))

    def test_active_index_and_descendants_are_rejected_as_output_roots(self) -> None:
        with self.assertRaises(ValueError):
            rebuild_db.ensure_safe_output_root(rebuild_db.ACTIVE_INDEX_PATH)
        with self.assertRaises(ValueError):
            rebuild_db.ensure_safe_output_root(
                rebuild_db.ACTIVE_INDEX_PATH / "nested-version"
            )

        rebuild_db.ensure_safe_output_root(
            rebuild_db.ACTIVE_INDEX_PATH.parent / "scheme_db_versions"
        )

    def test_default_cli_mode_does_not_call_index_builder(self) -> None:
        prepared = prepared_fixture()
        output = io.StringIO()

        with (
            patch("rebuild_db.prepare_index", return_value=prepared),
            patch("rebuild_db.build_index") as build_index,
            redirect_stdout(output),
        ):
            exit_code = rebuild_db.main(
                ["--source", "ignored.json", "--output-root", "planned-indexes"]
            )

        self.assertEqual(exit_code, 0)
        build_index.assert_not_called()
        self.assertIn("No index files were written", output.getvalue())

    def test_documents_come_from_general_faq_answers(self) -> None:
        question = "Q: What documents are required?\nA: "
        for answer, expected in (
            (
                "1. Aadhaar Card.\n2. Bank Passbook.\n3. 8-A Copy (land record).",
                ("Aadhaar Card", "Bank Passbook", "8-A Copy (land record)"),
            ),
            (
                "The required documents include identity proof (Aadhaar, PAN), "
                "caste or income certificate, and a bank passbook, etc.<br>",
                (
                    "Identity proof (Aadhaar, PAN)",
                    "Caste or income certificate",
                    "A bank passbook",
                ),
            ),
            ("Aadhaar card, aadhaar card, ration card.", ("Aadhaar card", "Ration card")),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(documents_from_faqs(question + answer), expected)

    def test_unclear_document_answers_give_nothing(self) -> None:
        for faqs in (
            None,
            "Q: What documents are required?\nA: Please see the guidelines.",
            "Q: What documents are required?\nA: You must visit the office. Staff will help.",
            "Q: What documents are required?\nA: Any one of the following: Aadhaar card, ration card.",
            "Q: What documents are required?\nA: Identity proof such as Aadhaar, voter ID.",
            "Q: Is an Aadhaar card mandatory?\nA: Aadhaar card, ration card.",
            "Q: What additional documents are required after selection?\nA: Aadhaar card.",
            "Q: Who verifies the documents?\nA: Aadhaar card, ration card.",
            "Q: What documents are required?\nA: " + "identity certificate " * 10,
        ):
            with self.subTest(faqs=faqs):
                self.assertEqual(documents_from_faqs(faqs), ())

    def test_faq_documents_reach_chunk_metadata_without_changing_the_record(self) -> None:
        faqs = "Q: What documents are required?\nA: Aadhaar card, ration card."
        records, _ = validate_schemes([scheme_fixture(faqs=faqs)])

        chunks = build_chunks(records)

        self.assertEqual(records[0].required_documents, ())
        self.assertEqual(
            json.loads(chunks[0].metadata["required_documents"]),
            ["Aadhaar card", "Ration card"],
        )
        listed, _ = validate_schemes(
            [scheme_fixture(faqs=faqs, required_documents=["Land record"])]
        )
        self.assertEqual(
            json.loads(build_chunks(listed)[0].metadata["required_documents"]), ["Land record"]
        )


if __name__ == "__main__":
    unittest.main()
