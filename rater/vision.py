"""Per-frame screen state and teacher-on-camera checks (OpenCV YuNet)."""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from .types import FrameInfo, FrameKind, FrameRef

Face = tuple[int, int, int, int, float]
THUMB_ROI = (0.75, 0.0, 1.0, 0.25)       # Zoom's active-speaker thumbnail during screen share
BIG_FACE_FRAC = 0.02


def yunet_path() -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")


class FaceDetector:
    def __init__(self, model_path: str, score: float = 0.6):
        self._det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score, 0.3, 5000)

    def detect(self, bgr: np.ndarray) -> list[Face]:
        h, w = bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(bgr)
        if faces is None:
            return []
        return [(int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[14])) for f in faces]


def classify_frame(gray: np.ndarray, faces: list[Face]) -> FrameKind:
    h, w = gray.shape
    if any(fw * fh >= BIG_FACE_FRAC * h * w for (_, _, fw, fh, _) in faces):
        return "speaker"
    bright_frac = float((gray > 170).mean())
    if gray.mean() < 45 and bright_frac < 0.03:
        return "camera_off"
    edges = float(cv2.Canny(gray, 80, 160).mean()) / 255.0
    if edges > 0.02 or bright_frac > 0.25:
        return "share"
    return "other"


def face_metrics(gray: np.ndarray, face: Face) -> tuple[float | None, float | None]:
    x, y, w, h, _ = face
    x0, y0 = max(0, x), max(0, y)
    crop = gray[y0: y0 + max(0, h), x0: x0 + max(0, w)]
    if crop.size < 64:
        return None, None
    small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    return float(np.median(crop)), float(cv2.Laplacian(small, cv2.CV_64F).var())


def _in_thumb(face: Face, w: int, h: int) -> bool:
    cx, cy = face[0] + face[2] / 2, face[1] + face[3] / 2
    x0, y0, x1, y1 = THUMB_ROI
    return x0 * w <= cx <= x1 * w and y0 * h <= cy <= y1 * h


def analyse_frame(bgr: np.ndarray, detector) -> tuple[FrameKind, bool, bool, float | None, float | None]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    faces = detector.detect(bgr)
    kind = classify_frame(gray, faces)
    big = [f for f in faces if f[2] * f[3] >= BIG_FACE_FRAC * h * w]
    thumb = [f for f in faces if f not in big and _in_thumb(f, w, h)]
    if not big and not thumb:            # second look: upscale the thumbnail corner
        x0, y0, x1, y1 = (int(THUMB_ROI[0] * w), int(THUMB_ROI[1] * h), int(THUMB_ROI[2] * w), int(THUMB_ROI[3] * h))
        roi = cv2.resize(bgr[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        thumb = [(x0 + f[0] // 2, y0 + f[1] // 2, f[2] // 2, f[3] // 2, f[4]) for f in detector.detect(roi)]
    best = max(big or thumb, key=lambda f: f[2] * f[3], default=None)
    luma, sharp = face_metrics(gray, best) if best else (None, None)
    return kind, bool(big), bool(thumb), luma, sharp


def run_vision(frames: list[FrameRef], detector, on_progress: Callable[[float], None] | None = None) -> list[FrameInfo]:
    out = []
    for k, fr in enumerate(frames):
        bgr = cv2.imread(fr.path)
        if bgr is None:
            continue
        kind, full, thumb, luma, sharp = analyse_frame(bgr, detector)
        out.append(FrameInfo(fr.t, kind, full, thumb, luma, sharp))
        if on_progress and k % 20 == 0:
            on_progress(k / max(1, len(frames)))
    return out
