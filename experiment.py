"""Compare both classifiers on the same stratified test split."""

from collections import Counter

import numpy as np

from classifier import train_classifier
from lipreading import predict_phrase


def split_examples(examples, seed=42):
    groups = {}
    seen = {}
    for phrase, motion in examples:
        fingerprint = motion.astype("<f4").tobytes()
        if fingerprint in seen:
            if seen[fingerprint] != phrase:
                raise ValueError("يوجد مثال مكرر تحت عبارتين مختلفتين.")
            continue
        seen[fingerprint] = phrase
        groups.setdefault(phrase, []).append((phrase, motion))
    if len(groups) < 2 or min(map(len, groups.values())) < 3:
        raise ValueError("تحتاج المقارنة إلى ثلاث تسجيلات مختلفة على الأقل لكل عبارة وعبارتين على الأقل.")
    rng = np.random.default_rng(seed)
    training, testing = [], []
    for phrase in sorted(groups):
        group = groups[phrase]
        order = rng.permutation(len(group))
        test_size = max(1, round(len(group) * .25))
        testing.extend(group[index] for index in order[:test_size])
        training.extend(group[index] for index in order[test_size:])
    return training, testing


def compare_models(examples):
    training, testing = split_examples(examples)
    model = train_classifier(training)
    predictors = {
        "مطابقة أقرب مثال": lambda motion: predict_phrase(motion, training),
        "المصنّف المدرّب": model.predict,
    }
    matrices = {
        method: Counter((phrase, predict(motion)) for phrase, motion in testing)
        for method, predict in predictors.items()
    }
    return len(training), len(testing), matrices
