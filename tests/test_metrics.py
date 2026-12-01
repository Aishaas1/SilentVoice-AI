import unittest

from metrics import summarize_matrix


class MetricsTests(unittest.TestCase):
    def test_summary_includes_ambiguous_cases(self):
        matrix = {
            ("مرحبًا", "مرحبًا"): 2,
            ("مرحبًا", None): 1,
            ("شكرًا", "مرحبًا"): 1,
            ("شكرًا", "شكرًا"): 3,
        }
        summary = summarize_matrix(matrix, ["مرحبًا", "شكرًا"])
        self.assertAlmostEqual(summary["accuracy"], 5 / 7)
        self.assertEqual(len(summary["confusion"]), 4)
        self.assertGreater(summary["macro_f1"], .6)
