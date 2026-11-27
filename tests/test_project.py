import unittest

import numpy as np

from evaluate import evaluate
from lipreading import predict_phrase
from profiles import FEATURE_SHAPE, export_profile, import_profile


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.first = np.zeros(FEATURE_SHAPE, dtype=np.float32)
        self.second = np.ones(FEATURE_SHAPE, dtype=np.float32)

    def test_profile_round_trip(self):
        data = export_profile([("مرحبًا", self.first)]).encode("utf-8")
        [(phrase, motion)] = import_profile(data)
        self.assertEqual(phrase, "مرحبًا")
        np.testing.assert_array_equal(motion, self.first)

    def test_profile_rejects_invalid_shape(self):
        with self.assertRaises(ValueError):
            import_profile(b'{"version":1,"examples":[{"phrase":"Hi","motion":[0]}]}')

    def test_close_matches_are_ambiguous(self):
        self.assertIsNone(predict_phrase(
            self.second / 2, [("مرحبًا", self.first), ("شكرًا", self.second)]
        ))

    def test_evaluation_holds_out_recordings(self):
        examples = [
            ("مرحبًا", self.first), ("مرحبًا", self.first + .01),
            ("شكرًا", self.second), ("شكرًا", self.second - .01),
        ]
        self.assertEqual(evaluate(examples), (4, 0, 4))

    def test_evaluation_requires_multiple_recordings_per_phrase(self):
        with self.assertRaises(ValueError):
            evaluate([("مرحبًا", self.first), ("شكرًا", self.second)])
