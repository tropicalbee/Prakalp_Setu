import unittest
from unittest import mock

from retrieval import (
    CONFIDENT_NAME_SCORE,
    RERANK_CANDIDATE_LIMIT,
    RetrievalEvaluationCase,
    SchemeNameIndex,
    SchemeSearchService,
    SearchFilters,
    VectorCandidate,
    evaluate_retrieval,
    query_terms,
)
from scheme_ingestion import (
    SchemeRecord,
    build_chunks,
    embedding_is_multilingual,
    embedding_options,
)


def record_fixture(**overrides: object) -> SchemeRecord:
    values: dict[str, object] = {
        "scheme_id": "scholarship-1",
        "slug": "student-scholarship",
        "name": "National Student Scholarship",
        "ministry": "Education Ministry",
        "states": ["All"],
        "description": "Scholarship support for students pursuing higher education.",
        "tags": ["Student", "Scholarship"],
        "categories": ["Education"],
        "eligibility_criteria": "Students with annual family income below the limit qualify.",
        "benefits_details": "Tuition assistance is paid to selected students.",
        "application_process": "Apply with an income certificate and student document.",
    }
    values.update(overrides)
    return SchemeRecord.model_validate(values)


def retrieval_chunks():
    return build_chunks(
        (
            record_fixture(),
            record_fixture(
                scheme_id="farmer-1",
                slug="farmer-income-support",
                name="Small Farmer Income Support",
                ministry="Agriculture Ministry",
                states=["All"],
                description="Income assistance for small and marginal farmers.",
                tags=["Farmer", "Agriculture"],
                categories=["Agriculture"],
                eligibility_criteria="The applicant must be a small landholding farmer.",
                benefits_details="Eligible farmers receive direct income assistance.",
                application_process="Apply with land records.",
            ),
            record_fixture(
                scheme_id="health-1",
                slug="family-health-insurance",
                name="Family Health Insurance",
                ministry="Health Ministry",
                states=["All"],
                description="Health insurance cover for low-income families.",
                tags=["Health", "Insurance"],
                categories=["Health"],
                eligibility_criteria="Low-income households may qualify.",
                benefits_details="Cashless hospital treatment is covered.",
                application_process="Apply using the household identity document.",
            ),
            record_fixture(
                scheme_id="housing-ka",
                slug="karnataka-rural-housing",
                name="Karnataka Rural Housing",
                ministry="Housing Department",
                states=["Karnataka"],
                description="Housing assistance for rural Karnataka households.",
                tags=["Housing"],
                categories=["Housing"],
                eligibility_criteria="The household must live in rural Karnataka.",
                benefits_details="A housing construction grant is provided.",
                application_process="Apply at the local housing office.",
            ),
            record_fixture(
                scheme_id="housing-mh",
                slug="maharashtra-rural-housing",
                name="Maharashtra Rural Housing",
                ministry="Housing Department",
                states=["Maharashtra"],
                description="Housing assistance for rural Maharashtra households.",
                tags=["Housing"],
                categories=["Housing"],
                eligibility_criteria="The household must live in rural Maharashtra.",
                benefits_details="A housing construction grant is provided.",
                application_process="Apply at the local housing office.",
            ),
            record_fixture(
                scheme_id="inactive-pension",
                slug="closed-pension",
                name="Closed Pension Programme",
                ministry="Social Welfare Ministry",
                states=["All"],
                description="An old age pension programme that is no longer active.",
                tags=["Pension"],
                categories=["Social Welfare"],
                eligibility_criteria="Older residents were eligible.",
                benefits_details="A monthly pension was previously provided.",
                application_process="Applications are closed.",
                publication_status="inactive",
            ),
        )
    )


class QueryNormalizationTests(unittest.TestCase):
    def test_domain_terms_are_normalized_across_supported_scripts(self) -> None:
        cases = {
            "छात्रवृत्ति": "scholarship",
            "বৃত্তি": "scholarship",
            "உதவித்தொகை": "scholarship",
            "రైతు": "farmer",
            "ખેડૂત": "farmer",
            "കർഷകൻ": "farmer",
            "ਵਜ਼ੀਫ਼ਾ": "scholarship",
            "କୃଷକ": "farmer",
        }
        for source_term, expected in cases.items():
            with self.subTest(source_term=source_term):
                self.assertIn(expected, query_terms(source_term))

    def test_stopwords_and_english_plurals_are_normalized(self) -> None:
        self.assertEqual(
            query_terms("Which scholarships are for students?"),
            ("scholarship", "student"),
        )

    def test_spelling_variants_and_spoken_numbers_meet_in_one_form(self) -> None:
        cases = {
            "unorganised workers": "unorganized workers",
            "labourers": "labourer",
            "labor": "labour",
            "instalments": "installment",
            "after sixty": "after 60",
        }
        for spoken, written in cases.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(query_terms(spoken), query_terms(written))


class EmbeddingOptionsTests(unittest.TestCase):
    def test_existing_model_keeps_its_plain_options(self) -> None:
        self.assertEqual(
            embedding_options("all-MiniLM-L6-v2"),
            {"model_name": "all-MiniLM-L6-v2", "model_kwargs": {"local_files_only": True}},
        )
        self.assertFalse(embedding_is_multilingual("all-MiniLM-L6-v2"))

    def test_e5_models_use_their_task_prefixes(self) -> None:
        options = embedding_options("intfloat/multilingual-e5-small")

        self.assertEqual(options["encode_kwargs"]["prompt"], "passage: ")
        self.assertEqual(options["query_encode_kwargs"]["prompt"], "query: ")
        self.assertTrue(embedding_is_multilingual("intfloat/multilingual-e5-small"))


class SchemeSearchServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = retrieval_chunks()
        self.service = SchemeSearchService(self.chunks, min_confidence=0.15)

    def test_section_chunks_and_multilingual_queries_are_ranked(self) -> None:
        response = self.service.search("छात्रवृत्ति eligibility")

        self.assertFalse(response.rejected)
        self.assertEqual(response.evidence[0].scheme_id, "scholarship-1")
        self.assertEqual(response.evidence[0].section, "eligibility")
        self.assertIn("annual family income", response.evidence[0].supporting_text)

    def test_topic_filter_excludes_unrelated_candidates_before_ranking(self) -> None:
        business = record_fixture(
            scheme_id="textile-1", slug="textile-incentive", name="West Bengal Textile Incentive",
            states=["West Bengal"], categories=["Business & Entrepreneurship"], tags=["Textile"],
            description="Textile incentives for West Bengal enterprises.",
        )
        service = SchemeSearchService(
            [*self.chunks, *build_chunks((business,))],
            min_confidence=0.15,
        )

        result = service.search(
            "student education scholarship West Bengal eligibility",
            filters=SearchFilters(states=("West Bengal",), topic_terms=("education", "student", "scholarship")),
        )

        self.assertFalse(result.rejected)
        self.assertEqual({item.scheme_id for item in result.evidence}, {"scholarship-1"})

    def test_state_and_category_filters_are_applied_before_results(self) -> None:
        response = self.service.search(
            "rural housing assistance",
            filters=SearchFilters(
                states=("Karnataka",),
                categories=("Housing",),
            ),
        )

        result_ids = {item.scheme_id for item in response.evidence}
        self.assertIn("housing-ka", result_ids)
        self.assertNotIn("housing-mh", result_ids)

    def test_inactive_schemes_are_excluded_unless_requested(self) -> None:
        default_response = self.service.search("old age pension")
        included_response = self.service.search(
            "old age pension",
            filters=SearchFilters(include_inactive=True),
        )

        self.assertTrue(default_response.rejected)
        self.assertIn(
            "inactive-pension",
            {item.scheme_id for item in included_response.evidence},
        )

    def test_unknown_query_is_rejected_instead_of_returning_unrelated_data(self) -> None:
        response = self.service.search("xylophonic quasars")

        self.assertTrue(response.rejected)
        self.assertEqual(response.rejection_reason, "no_candidates")
        self.assertEqual(response.evidence, ())

    def test_vector_candidates_are_fused_with_lexical_results(self) -> None:
        farmer_chunk = next(
            chunk
            for chunk in self.chunks
            if chunk.metadata["scheme_id"] == "farmer-1"
            and chunk.metadata["section"] == "overview"
        )

        def vector_search(query: str, limit: int):
            del query, limit
            return (
                VectorCandidate(
                    page_content=farmer_chunk.page_content,
                    metadata=farmer_chunk.metadata,
                    relevance_score=0.95,
                ),
            )

        service = SchemeSearchService(
            self.chunks,
            vector_search=vector_search,
            min_confidence=0.15,
        )
        response = service.search("cultivator livelihood aid")

        self.assertFalse(response.rejected)
        self.assertEqual(response.evidence[0].scheme_id, "farmer-1")
        self.assertEqual(response.evidence[0].vector_score, 0.95)

    def test_reranker_promotes_the_passage_it_reads_as_relevant(self) -> None:
        def reranker(query: str, passages):
            del query
            return [1.0 if "Farmer" in passage else 0.0 for passage in passages]

        plain = SchemeSearchService(self.chunks, min_confidence=0.15)
        reranked = SchemeSearchService(self.chunks, reranker=reranker, min_confidence=0.15)
        query = "support for students scholarship income"

        self.assertEqual(plain.search(query).evidence[0].scheme_id, "scholarship-1")
        with mock.patch.multiple("retrieval", RERANK_WEIGHT=3.0, RERANK_CANDIDATE_LIMIT=50):
            response = reranked.search(query)
        self.assertEqual(response.evidence[0].scheme_id, "farmer-1")
        self.assertFalse(response.reranker_degraded)

    def test_reranker_reads_only_the_small_candidate_pool(self) -> None:
        pool_sizes: list[int] = []

        def reranker(query: str, passages):
            del query
            pool_sizes.append(len(passages))
            return [0.0] * len(passages)

        SchemeSearchService(self.chunks, reranker=reranker, min_confidence=0.15).search(
            "income assistance for students, farmers and families"
        )

        self.assertLessEqual(pool_sizes[0], RERANK_CANDIDATE_LIMIT)
        self.assertLessEqual(RERANK_CANDIDATE_LIMIT, 5)

    def test_reranker_failure_keeps_the_hybrid_ranking(self) -> None:
        def failing_reranker(query: str, passages):
            del query, passages
            raise RuntimeError("reranker unavailable")

        def short_reranker(query: str, passages):
            del query, passages
            return [1.0]

        for broken_reranker in (failing_reranker, short_reranker):
            with self.subTest(reranker=broken_reranker.__name__):
                service = SchemeSearchService(
                    self.chunks,
                    reranker=broken_reranker,
                    min_confidence=0.15,
                )
                response = service.search("student scholarship")
                self.assertFalse(response.rejected)
                self.assertTrue(response.reranker_degraded)
                self.assertEqual(response.evidence[0].scheme_id, "scholarship-1")

    def test_vector_confidence_uses_the_scale_of_the_embedding_model(self) -> None:
        passage = self.chunks[0]

        def vector_search(query: str, limit: int):
            del query, limit
            return (VectorCandidate(passage.page_content, passage.metadata, 0.7),)

        def rejected(multilingual: bool) -> bool:
            return SchemeSearchService(
                self.chunks,
                vector_search=vector_search,
                multilingual_vectors=multilingual,
                min_confidence=0.3,
            ).search("zebra quantum").rejected

        self.assertFalse(rejected(False))
        self.assertTrue(rejected(True))

    def test_only_multilingual_vectors_receive_the_original_script(self) -> None:
        queries: list[str] = []

        def vector_search(query: str, limit: int):
            del limit
            queries.append(query)
            return ()

        for multilingual in (False, True):
            SchemeSearchService(
                self.chunks,
                vector_search=vector_search,
                multilingual_vectors=multilingual,
                min_confidence=0.15,
            ).search("छात्रवृत्ति")

        self.assertEqual(queries, ["scholarship", "छात्रवृत्ति"])

    def test_scope_follows_whether_the_state_is_known(self) -> None:
        shared = {
            "ministry": "Housing Department",
            "description": "Rural housing assistance for households.",
            "tags": ["Housing"],
            "categories": ["Housing"],
            "eligibility_criteria": "The household must be rural.",
            "benefits_details": "A construction grant is provided.",
            "application_process": "Apply at the housing office.",
        }
        service = SchemeSearchService(
            build_chunks(
                (
                    record_fixture(
                        scheme_id="housing-all",
                        slug="national-housing",
                        name="Gramin Awas Yojana",
                        states=["All"],
                        **shared,
                    ),
                    record_fixture(
                        scheme_id="housing-ka",
                        slug="karnataka-housing",
                        name="Grameena Vasati Yojana",
                        states=["Karnataka"],
                        **shared,
                    ),
                )
            ),
            min_confidence=0.15,
        )

        unknown = service.search("rural housing assistance")
        known = service.search(
            "rural housing assistance",
            filters=SearchFilters(states=("Karnataka",)),
        )

        self.assertEqual(unknown.evidence[0].scheme_id, "housing-all")
        self.assertEqual(known.evidence[0].scheme_id, "housing-ka")

    def test_vector_failure_degrades_to_lexical_search(self) -> None:
        def failing_vector_search(query: str, limit: int):
            del query, limit
            raise RuntimeError("vector store unavailable")

        service = SchemeSearchService(
            self.chunks,
            vector_search=failing_vector_search,
            min_confidence=0.15,
        )
        response = service.search("student scholarship")

        self.assertFalse(response.rejected)
        self.assertTrue(response.vector_degraded)
        self.assertEqual(response.evidence[0].scheme_id, "scholarship-1")

    def test_vector_results_without_scheme_identity_are_rejected(self) -> None:
        def invalid_vector_search(query: str, limit: int):
            del query, limit
            return (
                VectorCandidate(
                    page_content="Unscoped legacy index content",
                    metadata={"name": ""},
                    relevance_score=1.0,
                ),
            )

        service = SchemeSearchService(
            self.chunks,
            vector_search=invalid_vector_search,
            min_confidence=0.15,
        )
        response = service.search("student scholarship")

        self.assertTrue(response.vector_degraded)
        self.assertTrue(all(item.scheme_id for item in response.evidence))
        self.assertEqual(response.evidence[0].scheme_id, "scholarship-1")

    def test_retrieval_evaluation_meets_fixture_quality_gate(self) -> None:
        evaluation = evaluate_retrieval(
            self.service,
            (
                RetrievalEvaluationCase(
                    "student scholarship",
                    frozenset({"scholarship-1"}),
                ),
                RetrievalEvaluationCase(
                    "কৃষক income support",
                    frozenset({"farmer-1"}),
                ),
                RetrievalEvaluationCase(
                    "low income health insurance",
                    frozenset({"health-1"}),
                ),
                RetrievalEvaluationCase(
                    "unrelated xylophonic quasars",
                    frozenset(),
                ),
            ),
            limit=10,
        )

        self.assertEqual(evaluation.recall_at_limit, 1.0)
        self.assertEqual(evaluation.mean_reciprocal_rank, 1.0)
        self.assertEqual(evaluation.rejection_accuracy, 1.0)


class MisspelledNameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = SchemeNameIndex(
            {
                "kanya": "Kanyashree Prakalpa",
                "atal": "Atal Pension Yojana",
                "seed": "Seed Capital Scheme",
                "stand": "Stand-Up India",
                "worker": "PM Vishwakarma",
                "funeral": "Vishvakarma Funeral Assistance For Construction Workers",
            }
        )

    def assert_first(self, query: str, scheme_id: str) -> None:
        matches = self.index.match(query)
        self.assertTrue(matches, query)
        self.assertEqual(matches[0].scheme_id, scheme_id)
        self.assertGreaterEqual(matches[0].score, CONFIDENT_NAME_SCORE)

    def test_misspelled_and_romanised_names_reach_the_scheme(self) -> None:
        self.assert_first("kanyasree", "kanya")
        self.assert_first("atal pensioin yojna", "atal")
        self.assert_first("standup india", "stand")

    def test_a_word_spelled_as_in_another_name_can_still_be_a_misspelling(self) -> None:
        self.assert_first("vishvakarma yojana", "worker")

    def test_exact_names_skip_the_trigram_fallback(self) -> None:
        with mock.patch.object(self.index, "_misspelled_matches") as fallback:
            self.assert_first("Kanyashree Prakalpa", "kanya")
        fallback.assert_not_called()

    def test_one_shared_word_does_not_make_a_name_match(self) -> None:
        self.assertEqual(self.index._misspelled_matches("capital of France"), [])
        self.assertEqual(self.index.match("xylophonic quasars"), ())

    def test_scripts_without_a_latin_name_have_no_trigram_match(self) -> None:
        self.assertEqual(self.index.match("फ्रांस की राजधानी"), ())

    def test_an_empty_index_matches_nothing(self) -> None:
        self.assertEqual(SchemeNameIndex({}).match("kanyasree"), ())


if __name__ == "__main__":
    unittest.main()
