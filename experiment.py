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
        "المصنّف المدرّب": lambda motion: model.predict(motion, min_margin=.1),
    }
    matrices = {
        method: Counter((phrase, predict(motion)) for phrase, motion in testing)
        for method, predict in predictors.items()
    }
    return len(training), len(testing), matrices


def compare_participants(examples, participants):
    """Hold out each complete participant, and aggregate the same test clips."""
    if len(examples) != len(participants) or not all(participants):
        raise ValueError("أضيفي رمز المشارك لكل تسجيل قبل تقييم المشاركين.")
    groups = {}
    seen = {}
    for (phrase, motion), participant in zip(examples, participants, strict=True):
        fingerprint = motion.astype("<f4").tobytes()
        key = (participant, phrase)
        if fingerprint in seen:
            if seen[fingerprint] != key:
                raise ValueError("يوجد تسجيل مكرر تحت رمز مشارك أو عبارة مختلفة.")
            continue
        seen[fingerprint] = key
        groups.setdefault(participant, []).append((phrase, motion))
    if len(groups) < 2:
        raise ValueError("يلزم تسجيل مقاطع من مشاركين مختلفين على الأقل.")
    labels = {phrase for phrase, _ in examples}
    if len(labels) < 2:
        raise ValueError("أضيفي عبارتين مختلفتين على الأقل.")
    folds = []
    for participant, testing in sorted(groups.items()):
        training = [example for name, group in groups.items() if name != participant for example in group]
        if {phrase for phrase, _ in training} != labels:
            raise ValueError("سجّلي كل عبارة لدى مشاركين مختلفين على الأقل.")
        model = train_classifier(training)
        folds.append((participant, len(testing), {
            "مطابقة أقرب مثال": Counter((phrase, predict_phrase(motion, training)) for phrase, motion in testing),
            "المصنّف المدرّب": Counter((phrase, model.predict(motion, min_margin=.1)) for phrase, motion in testing),
        }))
    return folds
