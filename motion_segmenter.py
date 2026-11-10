"""
motion_segmenter.py  -  turns a stream of hand positions into gesture segments.

Pure Python/NumPy (no OpenCV, no MediaPipe) so it can be unit-tested and is
used IDENTICALLY by the dataset collector (Member 1) and the live app
(Member 3).  That guarantee is what makes the trained model valid live.

State machine
-------------
IDLE      --speed > START_SPEED-->                    RECORDING
RECORDING --speed < STOP_SPEED for STOP_HOLD_S-->     emit Segment -> IDLE
RECORDING --hand lost for LOST_TIMEOUT_S-->           emit Segment -> IDLE
RECORDING --longer than MAX_DURATION_S-->             emit Segment -> IDLE

A slow movement never starts a segment.  This is deliberate: after a swipe
you bring the hand back SLOWLY and the "return stroke" is simply ignored.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

import config as cfg


@dataclass
class Segment:
    t: np.ndarray            # timestamps in seconds (n,)
    x: np.ndarray            # palm-centre x, frame-height units (n,)
    y: np.ndarray            # palm-centre y, frame-height units (n,)
    hand_size: float

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])


class MotionSegmenter:
    def __init__(self,
                 start_speed=cfg.START_SPEED,
                 stop_speed=cfg.STOP_SPEED,
                 stop_hold=cfg.STOP_HOLD_S,
                 lost_timeout=cfg.LOST_TIMEOUT_S,
                 min_duration=cfg.MIN_DURATION_S,
                 max_duration=cfg.MAX_DURATION_S,
                 min_travel=cfg.MIN_TRAVEL,
                 alpha=cfg.SMOOTH_ALPHA,
                 speed_window=cfg.SPEED_WINDOW_S):
        self.start_speed = start_speed
        self.stop_speed = stop_speed
        self.stop_hold = stop_hold
        self.lost_timeout = lost_timeout
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_travel = min_travel
        self.alpha = alpha
        self.speed_window = speed_window
        self.speed = 0.0              # latest smoothed speed (hand-sizes / s), for the HUD
        self.hold_off_until = -1.0
        self._sm = None               # smoothed position
        self._sm_size = None
        self._hist = deque()          # recent (t, x, y) of the smoothed position
        self._reset_recording()

    # ------------------------------------------------------------ helpers
    def _reset_recording(self):
        self.recording = False
        self._buf = []                # list of (t, x, y)
        self._sizes = []
        self._slow_since = None
        self._last_seen = None

    @property
    def state(self) -> str:
        return "RECORDING" if self.recording else "IDLE"

    @property
    def trail(self):
        """Positions of the gesture currently being recorded (for drawing)."""
        return [(x, y) for _, x, y in self._buf]

    def hold_off(self, until_t: float):
        """Ignore new gestures until time `until_t` (cooldown)."""
        self.hold_off_until = until_t
        self._reset_recording()

    # -------------------------------------------------------------- update
    def update(self, t: float, pos: Optional[tuple], hand_size: Optional[float] = None
               ) -> Optional[Segment]:
        """Feed one frame.  pos = (x, y) or None when no hand is visible.
        Returns a Segment when a gesture has just finished, else None."""
        if pos is None:
            self._sm = None           # forget smoothing so a re-appearing hand does not "teleport"
            self._hist.clear()
            self.speed = 0.0
            if self.recording and t - self._last_seen >= self.lost_timeout:
                return self._finish(trim_to=None)
            return None

        x, y = pos
        if self._sm is None:
            self._sm = np.array([x, y], dtype=float)
            self._sm_size = hand_size
        else:
            self._sm = self.alpha * np.array([x, y]) + (1 - self.alpha) * self._sm
            self._sm_size = 0.8 * self._sm_size + 0.2 * hand_size
        cur = (t, float(self._sm[0]), float(self._sm[1]))

        # speed = displacement over the last `speed_window` seconds, in hand sizes / s
        self._hist.append(cur)
        while len(self._hist) > 2 and self._hist[1][0] <= t - self.speed_window:
            self._hist.popleft()
        t_ref, x_ref, y_ref = self._hist[0]
        dt = t - t_ref
        if dt >= 0.5 * self.speed_window:
            self.speed = float(np.hypot(cur[1] - x_ref, cur[2] - y_ref) / dt / self._sm_size)
        else:
            self.speed = 0.0

        if t < self.hold_off_until:
            return None

        if not self.recording:
            if self.speed >= self.start_speed:
                self.recording = True
                self._buf = list(self._hist)          # include the start of the movement
                self._sizes = [self._sm_size]
                self._slow_since = None
                self._last_seen = t
            return None

        # ---- recording
        self._buf.append(cur)
        self._sizes.append(self._sm_size)
        self._last_seen = t
        if self.speed < self.stop_speed:
            if self._slow_since is None:
                self._slow_since = t
            if t - self._slow_since >= self.stop_hold:
                return self._finish(trim_to=self._slow_since)
        else:
            self._slow_since = None
        if t - self._buf[0][0] >= self.max_duration:
            return self._finish(trim_to=None)
        return None

    # -------------------------------------------------------------- finish
    def _finish(self, trim_to: Optional[float]) -> Optional[Segment]:
        buf, sizes = self._buf, self._sizes
        self._reset_recording()
        if trim_to is not None:
            keep = [i for i, (t, _, _) in enumerate(buf) if t <= trim_to]
            if len(keep) >= 2:
                buf = [buf[i] for i in keep]
        if len(buf) < 4:
            return None
        arr = np.array(buf)
        seg = Segment(t=arr[:, 0], x=arr[:, 1], y=arr[:, 2],
                      hand_size=float(np.median(sizes)))
        if seg.duration < self.min_duration:
            return None
        path = np.hypot(np.diff(seg.x), np.diff(seg.y)).sum() / seg.hand_size
        if path < self.min_travel:
            return None
        return seg
