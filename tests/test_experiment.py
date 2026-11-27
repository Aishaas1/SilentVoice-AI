import unittest

import numpy as np

from classifier import train_classifier
from experiment import compare_models, split_examples
from profiles import FEATURE_SHAPE


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.examples = [
            (label, np.full(FEATURE_SHAPE, level + offset, dtype=np.float32))
            for label, level in [("مرحبًا", -1), ("شكرًا", 1)]
            for offset in (0, .01, .02, .03)
        ]

    def test_classifier_learns_two_labels(self):
        model = train_classifier(self.examples)
        self.assertEqual(model.predict(np.full(FEATURE_SHAPE, -.95)), "مرحبًا")

    def test_split_groups_duplicate_features_before_holding_out(self):
        training, testing = split_examples(self.examples + [self.examples[0]])
        self.assertEqual((len(training), len(testing)), (6, 2))
        self.assertEqual({label for label, _ in testing}, {"مرحبًا", "شكرًا"})
        self.assertFalse(
            {motion.tobytes() for _, motion in training}
            & {motion.tobytes() for _, motion in testing}
        )

    def test_comparison_accounts_for_every_test_clip(self):
        _, test_count, results = compare_models(self.examples)
        for matrix in results.values():
            self.assertEqual(sum(matrix.values()), test_count)
            self.assertEqual(sum(matrix[label, label] for label in ("مرحبًا", "شكرًا")), test_count)
