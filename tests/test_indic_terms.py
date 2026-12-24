import ast
import pathlib
import unicodedata
import unittest

import indic_terms
import search_terms
from indic_terms import INDIC_TERM_ALIASES, LANGUAGES


def _hand_written_aliases() -> set[str]:
    """search_terms' own literal entries, read from source so merging this table in changes nothing."""

    tree = ast.parse(pathlib.Path(search_terms.__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_DOMAIN_TERM_ALIASES":
            return {
                unicodedata.normalize("NFKC", key.value)
                for key in node.value.keys
                if key is not None
            }
    raise AssertionError("_DOMAIN_TERM_ALIASES not found")


def _column_words(column: int) -> set[str]:
    return {
        word
        for row in indic_terms._TABLE.splitlines()
        if row and not row.startswith("#")
        for word in row.partition(":")[2].split(";")[column].strip().split("|")
        if word
    }


class IndicTermTableTests(unittest.TestCase):
    def test_key_mapped_to_two_words_fails(self):
        row = "{}: " + " ; ".join(["शब्द"] * len(LANGUAGES))
        with self.assertRaises(ValueError):
            indic_terms._build(row.format("land") + "\n" + row.format("loan"))

    def test_wrong_column_count_and_phrases_fail(self):
        with self.assertRaises(ValueError):
            indic_terms._build("land: शब्द")
        with self.assertRaises(ValueError):
            indic_terms._build("land: दो शब्द" + " ;" * (len(LANGUAGES) - 1))

    def test_values_are_canonical_index_terms(self):
        for value in set(INDIC_TERM_ALIASES.values()):
            with self.subTest(value=value):
                self.assertEqual(search_terms.index_terms(value), (value,))

    def test_every_language_has_enough_words(self):
        for column, language in enumerate(LANGUAGES):
            with self.subTest(language=language):
                self.assertGreaterEqual(len(_column_words(column)), 120)

    def test_keys_are_usable(self):
        existing = _hand_written_aliases()
        for key in INDIC_TERM_ALIASES:
            with self.subTest(key=key):
                self.assertFalse(any(character.isascii() for character in key))
                self.assertGreaterEqual(len(key), 3)
                self.assertEqual(unicodedata.normalize("NFC", key), key)
                self.assertEqual(unicodedata.normalize("NFKC", key), key)
                self.assertFalse(search_terms._is_indic_stopword(key))
                self.assertNotIn(key, existing)

    def test_unrelated_words_do_not_start_with_a_key(self):
        # increase, role, missing, BJP, far, legal section, "like", lamp, reform, dark
        unrelated = (
            "वृद्धि भूमिका गायब बीजेपी दिल्ली वीजा दामाद अंधेरा "
            "বৃদ্ধি ভূমিকা সুদূর ধারা "
            "વૃદ્ધિ ખાતરી ભાવના "
            "వంటి పూలే వరదక్షిణ పాలసీ భూమిక "
            "വിളക്ക് പാലം "
            "ସୁଧାର ଅନ୍ଧାର ସାରଣୀ"
        ).split()
        for word in unrelated:
            with self.subTest(word=word):
                self.assertEqual([key for key in INDIC_TERM_ALIASES if word.startswith(key)], [])


if __name__ == "__main__":
    unittest.main()
