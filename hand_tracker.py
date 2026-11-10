"""
hand_tracker.py  -  thin wrapper around MediaPipe Hands.

Returns, for every frame, the PALM CENTRE (mean of wrist + 4 finger-base
landmarks) and the HAND SIZE.  Both are expressed in units of frame HEIGHT
(x is multiplied by the aspect ratio) so that horizontal and vertical motion
are measured on the same scale.

Requires mediapipe==0.10.14 (the legacy `mp.solutions` API) on Python 3.9-3.12.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

PALM_IDS = (0, 5, 9, 13, 17)   # wrist + index/middle/ring/pinky MCP joints


@dataclass
class HandObservation:
    x: float                 # palm centre, units of frame height (left -> right)
    y: float                 # palm centre, units of frame height (top -> bottom)
    hand_size: float         # distance wrist -> middle-finger MCP
    landmarks: object        # raw MediaPipe landmarks (for drawing)


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.6, tracking_conf=0.5):
        try:
            import mediapipe as mp
            self._mp = mp
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=detection_conf,
                min_tracking_confidence=tracking_conf,
            )
        except AttributeError as exc:
            raise RuntimeError(
                "This MediaPipe version has no 'solutions' API. Install the "
                "pinned version:  pip install mediapipe==0.10.14  "
                "(Python 3.9 - 3.12)."
            ) from exc
        self._drawer = mp.solutions.drawing_utils
        self._connections = mp.solutions.hands.HAND_CONNECTIONS

    def process(self, bgr_frame) -> Optional[HandObservation]:
        """bgr_frame must already be mirrored (cv2.flip(frame, 1))."""
        import cv2
        h, w = bgr_frame.shape[:2]
        aspect = w / h
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        lm = result.multi_hand_landmarks[0]
        pts = np.array([[p.x * aspect, p.y] for p in lm.landmark])
        cx, cy = pts[list(PALM_IDS)].mean(axis=0)
        size = float(np.linalg.norm(pts[0] - pts[9]))
        if size < 1e-4:
            return None
        return HandObservation(float(cx), float(cy), size, lm)

    def draw(self, bgr_frame, obs: HandObservation):
        self._drawer.draw_landmarks(bgr_frame, obs.landmarks, self._connections)

    def close(self):
        self._hands.close()
