"""Read and write portable collections of mouth-motion examples."""

import json

import numpy as np

from lipreading import FRAME_COUNT

MAX_EXAMPLES = 250
MAX_PROFILE_BYTES = 48 * 1024 * 1024
FEATURE_SHAPE = (FRAME_COUNT, 12, 24)


def export_profile(examples, participants=None, mode="haar"):
    participants = [""] * len(examples) if participants is None else participants
    return json.dumps(
        {"version": 2, "mode": mode, "examples": [
            {"phrase": phrase, "motion": motion.astype(np.float32).tolist(), "participant": participant}
            for (phrase, motion), participant in zip(examples, participants, strict=True)
        ]},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def import_profile(data):
    return read_profile(data)[0]


def read_profile(data):
    if len(data) > MAX_PROFILE_BYTES:
        raise ValueError("ملف الأمثلة أكبر من الحجم المسموح.")
    try:
        profile = json.loads(data)
        if not isinstance(profile, dict) or profile.get("version") not in (1, 2):
            raise ValueError
        mode = profile.get("mode", "haar") if profile["version"] == 2 else "haar"
        if mode not in ("haar", "landmarks"):
            raise ValueError
        records = profile["examples"]
        if not isinstance(records, list) or not 1 <= len(records) <= MAX_EXAMPLES:
            raise ValueError
        examples = []
        participants = []
        for record in records:
            phrase = record["phrase"]
            if not isinstance(phrase, str) or not phrase.strip() or len(phrase) > 80:
                raise ValueError
            motion = np.asarray(record["motion"], dtype=np.float64)
            if motion.shape != FEATURE_SHAPE or not np.isfinite(motion).all():
                raise ValueError
            if np.max(np.abs(motion)) > 100:
                raise ValueError
            participant = record.get("participant", "") if profile["version"] == 2 else ""
            if not isinstance(participant, str) or len(participant) > 32:
                raise ValueError
            participants.append(participant.strip().upper())
            examples.append((phrase.strip(), motion.astype(np.float32)))
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as error:
        raise ValueError("ملف أمثلة غير صالح. اختَر ملف JSON صدّرته من التطبيق.") from error
    return examples, participants, mode
