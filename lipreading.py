"""Extract visual features and match clips to user-labelled examples."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

FRAME_COUNT = 24


def extract_features(video_bytes, suffix, mode="haar"):
    from lip_landmarks import LipTracker

    tracker = LipTracker() if mode == "landmarks" else None
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("clip" + suffix)
        path.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or not 1 <= fps <= 240:
                fps = 30
            stride = max(1, round(fps / 15))
            detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            features = []
            sampled = 0
            for index in range(round(fps * 8)):
                ok, frame = capture.read()
                if not ok:
                    break
                if index % stride:
                    continue
                sampled += 1
                height, width = frame.shape[:2]
                scale = min(1.0, 480 / max(height, width))
                frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if tracker:
                    reduced = tracker.crop(frame, gray, round(index * 1000 / fps))
                    if reduced is None:
                        continue
                else:
                    faces = detector.detectMultiScale(gray, minNeighbors=5, minSize=(48, 48))
                    if len(faces) != 1:
                        continue
                    x, y, w, h = faces[0]
                    mouth = gray[y + round(.61 * h):y + round(.98 * h),
                                 x + round(.16 * w):x + round(.84 * w)]
                    reduced = cv2.resize(mouth, (24, 12), interpolation=cv2.INTER_AREA)
                reduced = reduced.astype(np.float32)
                features.append((reduced - reduced.mean()) / max(float(reduced.std()), 10))
        finally:
            capture.release()
            if tracker:
                tracker.close()

    if len(features) < 8 or len(features) < sampled * .6:
        raise ValueError("تعذّر تتبّع وجه واحد بوضوح. جرّب تصوير الوجه مباشرة بإضاءة ثابتة.")
    return normalize_sequence(np.stack(features))


def normalize_sequence(frames):
    positions = np.linspace(0, len(frames) - 1, FRAME_COUNT)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, len(frames) - 1)
    weights = (positions - lower)[:, None, None]
    sequence = frames[lower] * (1 - weights) + frames[upper] * weights
    return sequence - sequence.mean(axis=0)


def rank_phrases(query, examples):
    """Rank labels by the distance to their nearest example."""
    distances = {}
    for label, sample in examples:
        distance = float(np.sqrt(np.mean((query - sample) ** 2)))
        distances[label] = min(distance, distances.get(label, float("inf")))
    return sorted(distances.items(), key=lambda item: item[1])


def predict_phrase(query, examples):
    ranked = rank_phrases(query, examples)
    if len(ranked) < 2 or ranked[0][1] >= .9 * ranked[1][1]:
        return None
    return ranked[0][0]
