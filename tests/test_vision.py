import cv2
import numpy as np

from rater.vision import analyse_frame, classify_frame, face_metrics


def _camera_off() -> np.ndarray:
    g = np.full((540, 960), 25, np.uint8)
    cv2.putText(g, "Teacher Name", (380, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 235, 2)
    return g


def _share() -> np.ndarray:
    g = np.full((540, 960), 240, np.uint8)
    for k in range(8):
        for j in range(8):
            if (k + j) % 2:
                g[30 + k * 60: 90 + k * 60, 240 + j * 60: 300 + j * 60] = 90
    return g


def test_camera_off_tile():
    assert classify_frame(_camera_off(), []) == "camera_off"


def test_shared_board_is_share():
    assert classify_frame(_share(), []) == "share"


def test_big_face_is_speaker():
    assert classify_frame(np.full((540, 960), 120, np.uint8), [(400, 150, 200, 240, 0.9)]) == "speaker"


def test_face_metrics_brightness_and_sharpness():
    g = np.full((540, 960), 30, np.uint8)
    g[100:300, 100:300] = 200
    luma, sharp = face_metrics(g, (100, 100, 200, 200, 0.9))
    assert luma == 200 and sharp == 0.0
    assert face_metrics(g, (0, 0, 3, 3, 0.9)) == (None, None)


class _FakeDet:
    def __init__(self, faces): self.faces = faces
    def detect(self, bgr): return self.faces


def test_analyse_frame_thumbnail_face():
    bgr = cv2.cvtColor(_share(), cv2.COLOR_GRAY2BGR)
    kind, full, thumb, luma, sharp = analyse_frame(bgr, _FakeDet([(860, 20, 40, 48, 0.8)]))
    assert kind == "share" and not full and thumb and luma is not None
