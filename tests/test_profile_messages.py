"""Hard profile messages in every supported language, with the facts a person would read in them."""

import json
import unittest
from pathlib import Path

from api_contracts import SupportedLocale
from eligibility import extract_profile_facts

MINIMUM_CORRECT_SHARE = 0.9
CASES = json.loads(Path(__file__).with_name("profile_messages.json").read_text(encoding="utf-8"))


def read_facts(case: dict) -> dict:
    facts = extract_profile_facts([case["message"]], run_id="test", pending_fact=case["pending_fact"])
    # A fact left unresolved counts as unknown.
    return {fact.key: fact.value for fact in facts if fact.status == "user_asserted"}


class ProfileMessageTests(unittest.TestCase):
    def test_every_language_is_covered(self):
        self.assertGreaterEqual(len(CASES), 80)
        self.assertEqual({case["language"] for case in CASES}, {locale.value for locale in SupportedLocale})

    def test_facts_are_read_correctly(self):
        wrong = [
            f"#{index} {case['language']} {case['note']}: expected {case['expected']}, got {got}"
            for index, case in enumerate(CASES)
            if (got := read_facts(case)) != case["expected"]
        ]
        right = len(CASES) - len(wrong)
        print(f"\nprofile messages read correctly: {right}/{len(CASES)}")
        self.assertGreaterEqual(right / len(CASES), MINIMUM_CORRECT_SHARE, "\n" + "\n".join(wrong))


if __name__ == "__main__":
    unittest.main()
