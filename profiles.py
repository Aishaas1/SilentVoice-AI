"""Read and write portable collections of mouth-motion examples."""

import json

import numpy as np

from lipreading import FRAME_COUNT

MAX_EXAMPLES = 100
MAX_PROFILE_BYTES = 16 * 1024 * 1024
FEATURE_SHAPE = (FRAME_COUNT, 12, 24)


def export_profile(examples):
    return json.dumps(
        {"version": 1, "examples": [
            {"phrase": phrase, "motion": motion.astype(np.float32).tolist()}
            for phrase, motion in examples
        ]},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def import_profile(data):
    if len(data) > MAX_PROFILE_BYTES:
        raise ValueError("ملف الأمثلة أكبر من الحجم المسموح.")
    try:
        profile = json.loads(data)
        if not isinstance(profile, dict) or profile.get("version") != 1:
            raise ValueError
        records = profile["examples"]
        if not isinstance(records, list) or not 1 <= len(records) <= MAX_EXAMPLES:
            raise ValueError
        examples = []
        for record in records:
            phrase = record["phrase"]
            if not isinstance(phrase, str) or not phrase.strip() or len(phrase) > 80:
                raise ValueError
            motion = np.asarray(record["motion"], dtype=np.float64)
            if motion.shape != FEATURE_SHAPE or not np.isfinite(motion).all():
                raise ValueError
            if np.max(np.abs(motion)) > 100:
                raise ValueError
            examples.append((phrase.strip(), motion.astype(np.float32)))
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as error:
        raise ValueError("ملف أمثلة غير صالح. اختَر ملف JSON صدّرته من التطبيق.") from error
    return examples
