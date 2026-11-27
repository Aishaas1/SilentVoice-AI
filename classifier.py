"""Train a regularized classifier on ordered mouth-motion descriptors."""

from dataclasses import dataclass

import numpy as np


def describe_motion(motion):
    # Pool 2×2 pixels, then keep the order of frames and their differences.
    frames = np.asarray(motion, dtype=np.float64).reshape(24, 6, 2, 12, 2).mean(axis=(2, 4))
    changes = np.diff(frames, axis=0)
    return np.concatenate((frames.ravel(), changes.ravel()))


@dataclass(frozen=True)
class MotionClassifier:
    labels: tuple
    center: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray

    def predict(self, motion, min_margin=0):
        scores = (describe_motion(motion) - self.center) @ self.weights + self.intercept
        order = np.argsort(-scores, kind="stable")
        if scores[order[0]] - scores[order[1]] < min_margin:
            return None
        return self.labels[int(order[0])]


def train_classifier(examples):
    labels = tuple(sorted({phrase for phrase, _ in examples}))
    if len(labels) < 2:
        raise ValueError("أضيفي أمثلة لعبارتين مختلفتين على الأقل.")
    features = np.stack([describe_motion(motion) for _, motion in examples])
    center = features.mean(axis=0)
    features -= center
    targets = np.eye(len(labels))[[labels.index(phrase) for phrase, _ in examples]]
    intercept = targets.mean(axis=0)
    gram = features @ features.T
    penalty = max(float(np.trace(gram)) / len(examples) * .1, 1e-6)
    coefficients = np.linalg.solve(
        gram + penalty * np.eye(len(examples)), targets - intercept
    )
    return MotionClassifier(labels, center, features.T @ coefficients, intercept)
