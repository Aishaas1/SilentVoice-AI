"""Evaluate a profile by holding out one recording at a time."""

import argparse
from collections import Counter
from pathlib import Path

from lipreading import predict_phrase
from profiles import MAX_PROFILE_BYTES, import_profile


def evaluate(examples):
    counts = Counter(phrase for phrase, _ in examples)
    if len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError("أضف عبارتين على الأقل ومقطعين مختلفين على الأقل لكل عبارة.")

    correct = ambiguous = 0
    for index, (expected, motion) in enumerate(examples):
        training = examples[:index] + examples[index + 1:]
        predicted = predict_phrase(motion, training)
        ambiguous += predicted is None
        correct += predicted == expected
    return correct, ambiguous, len(examples)


def main():
    parser = argparse.ArgumentParser(description="قيّم قدرة التطبيق على التمييز بين أمثلة ملف JSON.")
    parser.add_argument("profile", type=Path, help="ملف أمثلة مصدّر من التطبيق")
    args = parser.parse_args()
    try:
        with args.profile.open("rb") as file:
            examples = import_profile(file.read(MAX_PROFILE_BYTES + 1))
        correct, ambiguous, total = evaluate(examples)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"صحيحة: {correct}/{total} ({correct / total:.1%})")
    print(f"ملتبسة: {ambiguous}/{total}")
    print(f"خاطئة: {total - correct - ambiguous}/{total}")


if __name__ == "__main__":
    main()
