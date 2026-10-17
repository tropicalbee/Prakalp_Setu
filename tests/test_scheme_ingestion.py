from __future__ import annotations

import copy
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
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

    def test_runtime_config_requires_a_complete_compatible_manifest(self) -> None:
        manifest = prepared_fixture().manifest()

        config = runtime_config_from_manifest(Path("versioned-index"), manifest)

        self.assertEqual(config.embedding_model, DEFAULT_EMBEDDING_MODEL)
        self.assertEqual(config.collection_name, DEFAULT_COLLECTION_NAME)
        self.assertEqual(config.distance_metric, DEFAULT_DISTANCE_METRIC)
        self.assertEqual(config.expected_document_count, manifest["document_count"])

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


if __name__ == "__main__":
    unittest.main()
