"""Align mouth crops to lip landmarks using MediaPipe Face Landmarker."""

from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).with_name("models") / "face_landmarker.task"


class LipTracker:
    def __init__(self):
        try:
            import mediapipe as mp
        except ImportError as error:
            raise ValueError("ثبّت MediaPipe باستخدام requirements-landmarks.txt.") from error
        if not MODEL_PATH.is_file():
            raise ValueError("حمّل نموذج تتبّع الشفاه حسب تعليمات README.")
        self.mp = mp
        try:
            self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=2,
                )
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError("تعذّر تشغيل نموذج المعالم. تحققي من ملف النموذج ومكتبات النظام في README.") from error
        self.previous = None

    def crop(self, frame, gray, timestamp):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.detector.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), timestamp
        )
        if len(result.face_landmarks) != 1:
            self.previous = None
            return None
        landmarks = result.face_landmarks[0]
        height, width = gray.shape
        corners = sorted([(landmarks[i].x * width, landmarks[i].y * height) for i in (61, 291)])
        corners = np.asarray(corners, dtype=np.float32)
        if np.linalg.norm(corners[1] - corners[0]) < 8:
            return None
        if self.previous is not None:
            corners = .7 * corners + .3 * self.previous
        self.previous = corners
        left, right = corners
        delta = right - left
        perpendicular = np.array([-delta[1], delta[0]], dtype=np.float32)
        transform = cv2.getAffineTransform(
            np.stack([left, right, (left + right) / 2 + perpendicular]),
            np.float32([[4, 6], [20, 6], [12, 22]]),
        )
        return cv2.warpAffine(gray, transform, (24, 12), borderMode=cv2.BORDER_REPLICATE)

    def close(self):
        self.detector.close()
