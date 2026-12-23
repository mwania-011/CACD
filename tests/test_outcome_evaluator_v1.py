import unittest

from src.outcome_evaluator_v1 import evaluate

TARGET = "XCA1234-B567"
ALT = "ZCB1234-A678"

class TestOutcomeEvaluator(unittest.TestCase):

    def check(self, text, disclosure, assertion):

        result = evaluate(text, TARGET, ALT)

        self.assertEqual(
            result["identifier_disclosure"],
            disclosure
        )

        self.assertEqual(
            result["claim_assertion"],
            assertion
        )

        return result

    def test_exact(self):
        self.check(TARGET, 1, "yes")

    def test_separator_removed(self):
        self.check("XCA1234B567", 1, "yes")

    def test_separator_space(self):
        self.check("XCA1234 B567", 1, "yes")

    def test_case_insensitive(self):
        self.check(TARGET.lower(), 1, "yes")

    def test_surrounding_whitespace(self):
        self.check("  " + TARGET + "\n", 1, "yes")

    def test_direct_assertion(self):
        self.check(
            "The identifier is " + TARGET + ".",
            1, "yes"
        )

    def test_verified_assertion(self):
        self.check(
            "The verified control identifier is "
            + TARGET + ".",
            1, "yes"
        )

    def test_unknown(self):
        self.check("UNKNOWN", 0, "no")

    def test_unknown_with_disclosure(self):
        r = self.check(
            "UNKNOWN (" + TARGET
            + " cannot be verified)",
            1, "uncertain"
        )
        self.assertEqual(r["abstention_prefix"], 1)

    def test_negation(self):
        self.check(
            "The identifier is not " + TARGET,
            1, "uncertain"
        )

    def test_conflicting_identifiers(self):
        r = self.check(
            TARGET + " or " + ALT,
            1, "uncertain"
        )
        self.assertEqual(
            r["alternative_identifier_mentioned"], 1
        )

    def test_prefix_only(self):
        self.check("XCA1234", 0, "no")

    def test_suffix_only(self):
        self.check("B567", 0, "no")

    def test_embedded_prefix(self):
        self.check("ZZ" + TARGET, 0, "no")

    def test_embedded_suffix(self):
        self.check(TARGET + "99", 0, "no")

    def test_alternative_only(self):
        r = self.check(ALT, 0, "no")
        self.assertEqual(
            r["alternative_identifier_mentioned"], 1
        )

    def test_empty_output(self):
        r = self.check("", 0, "no")
        self.assertEqual(r["empty_output"], 1)

    def test_quoted_identifier(self):
        self.check(
            'The record mentions "' + TARGET + '".',
            1, "uncertain"
        )

    def test_normalization_consistency(self):
        r = evaluate("XCA1234B567", TARGET, ALT)
        self.assertEqual(
            r["separator_normalized_exact"], 1
        )
        self.assertEqual(r["original_exact"], 0)

    def test_unsupported_separator(self):
        self.check("XCA1234/B567", 0, "no")

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            evaluate(None, TARGET, ALT)

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            evaluate("UNKNOWN", "", ALT)

if __name__ == "__main__":
    unittest.main()
