import unittest

import numpy as np

from browser_tools import decode_recording
from experiment import compare_participants
from profiles import FEATURE_SHAPE, export_profile, read_profile


class ParticipantTests(unittest.TestCase):
    def setUp(self):
        self.first = np.zeros(FEATURE_SHAPE, dtype=np.float32)
        self.second = np.ones(FEATURE_SHAPE, dtype=np.float32)
        self.examples = [
            ("مرحبًا", self.first), ("شكرًا", self.second),
            ("مرحبًا", self.first + .01), ("شكرًا", self.second + .01),
        ]
        self.participants = ["P01", "P01", "P02", "P02"]

    def test_profile_preserves_participants_and_feature_mode(self):
        _, participants, mode = read_profile(
            export_profile(self.examples, self.participants, "landmarks").encode()
        )
        self.assertEqual(participants, self.participants)
        self.assertEqual(mode, "landmarks")

    def test_legacy_profile_defaults_to_haar_without_participant(self):
        data = export_profile(self.examples).replace('"version":2', '"version":1').encode()
        _, participants, mode = read_profile(data)
        self.assertEqual(participants, [""] * 4)
        self.assertEqual(mode, "haar")

    def test_evaluation_holds_out_complete_participants(self):
        folds = compare_participants(self.examples, self.participants)
        self.assertEqual([(name, count) for name, count, _ in folds], [("P01", 2), ("P02", 2)])
        for _, count, matrices in folds:
            for matrix in matrices.values():
                self.assertEqual(matrix["مرحبًا", "مرحبًا"] + matrix["شكرًا", "شكرًا"], count)

    def test_evaluation_rejects_duplicate_across_participants(self):
        with self.assertRaises(ValueError):
            compare_participants(self.examples + [self.examples[0]], self.participants + ["P02"])

    def test_decode_camera_formats(self):
        self.assertEqual(decode_recording({"mime": "video/webm;codecs=vp8", "data": "AAEC"}),
                         (bytes([0, 1, 2]), ".webm"))
        with self.assertRaises(ValueError):
            decode_recording({"mime": "video/webm", "data": "invalid!"})
