"""
features.py  -  converts a gesture trajectory into a fixed-length feature vector.

Used by BOTH train_model.py (Member 2) and presentation_controller.py (Member 3).

Idea: a dynamic gesture is a path in the plane.  We
  1. resample the path to N_POINTS (x, y) points evenly in TIME,
  2. express it relative to its starting point and in units of hand size
     (so it does not matter where you stand or how big your hand looks),
  3. add a few hand-crafted shape descriptors that make classical ML easy:
     net displacement, path length, straightness, bounding box, total turning
     angle (a circle turns ~ +/-360 degrees, a swipe turns ~0), speed, ...

y is flipped so that UP is positive.
"""
import numpy as np

import config as cfg

_EPS = 1e-9


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def resample(t, x, y, n=cfg.N_POINTS):
    """Resample a trajectory to n points evenly spaced in time."""
    tt = np.linspace(t[0], t[-1], n)
    return np.interp(tt, t, x), np.interp(tt, t, y)


def segment_to_row(seg, label, user, session) -> dict:
    """Segment -> one dataset.csv row (dict keyed by cfg.CSV_COLUMNS)."""
    xs, ys = resample(seg.t, seg.x, seg.y)
    row = {"label": label, "user": user, "session": session,
           "duration": round(seg.duration, 4), "hand_size": round(seg.hand_size, 5)}
    row.update({f"x{i}": round(float(v), 5) for i, v in enumerate(xs)})
    row.update({f"y{i}": round(float(v), 5) for i, v in enumerate(ys)})
    return row


def segment_to_raw(seg) -> np.ndarray:
    """Segment -> raw vector [duration, hand_size, x0..x15, y0..y15]."""
    xs, ys = resample(seg.t, seg.x, seg.y)
    return np.concatenate([[seg.duration, seg.hand_size], xs, ys])


def _feature_names():
    names = [f"px{i}" for i in range(1, cfg.N_POINTS)] + \
            [f"py{i}" for i in range(1, cfg.N_POINTS)]
    names += ["net_dx", "net_dy", "path_len", "net_dist", "straightness",
              "bbox_w", "bbox_h", "turn_signed", "turn_abs", "turn_total_abs",
              "mean_speed", "peak_speed", "duration",
              "x_reversals", "y_reversals", "dir_sin", "dir_cos",
              "x_max", "x_min", "y_max", "y_min"]
    return names


FEATURE_NAMES = _feature_names()


def features_from_raw(raw: np.ndarray) -> np.ndarray:
    """raw = [duration, hand_size, x0..x15, y0..y15]  ->  feature vector."""
    n = cfg.N_POINTS
    duration, hs = float(raw[0]), float(raw[1])
    xs, ys = raw[2:2 + n], raw[2 + n:2 + 2 * n]
    duration = max(duration, 1e-3)
    hs = max(hs, 1e-4)

    px = (xs - xs[0]) / hs
    py = -(ys - ys[0]) / hs                      # up = positive
    dx, dy = np.diff(px), np.diff(py)
    step = np.hypot(dx, dy)
    path = float(step.sum())
    net = float(np.hypot(px[-1], py[-1]))
    straight = net / (path + _EPS)

    moving = step > 0.02
    ang = np.arctan2(dy, dx)[moving]
    dang = _wrap(np.diff(ang)) if len(ang) > 1 else np.array([0.0])
    turn_signed = float(dang.sum())

    def reversals(d):
        s = np.sign(d[np.abs(d) > 0.02])
        return float(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0.0

    direction = np.arctan2(py[-1], px[-1]) if net > 0.3 else 0.0
    dir_sin, dir_cos = (np.sin(direction), np.cos(direction)) if net > 0.3 else (0.0, 0.0)

    feats = np.concatenate([
        px[1:], py[1:],
        [px[-1], py[-1], path, net, straight,
         np.ptp(px), np.ptp(py), turn_signed, abs(turn_signed), float(np.abs(dang).sum()),
         path / duration, float(step.max()) * (n - 1) / duration, duration,
         reversals(dx), reversals(dy), dir_sin, dir_cos,
         float(px.max()), float(px.min()), float(py.max()), float(py.min())],
    ])
    return feats.astype(float)


def features_from_segment(seg) -> np.ndarray:
    return features_from_raw(segment_to_raw(seg))


def features_from_dataframe(df) -> np.ndarray:
    """Vectorised helper for train_model.py (rows of dataset.csv)."""
    cols = ["duration", "hand_size"] + cfg.X_COLUMNS + cfg.Y_COLUMNS
    return np.vstack([features_from_raw(r) for r in df[cols].to_numpy(dtype=float)])


def mirror_raw(raw: np.ndarray) -> np.ndarray:
    """Left/right mirror a raw vector (used only for optional augmentation)."""
    n = cfg.N_POINTS
    out = raw.copy()
    xs = out[2:2 + n]
    out[2:2 + n] = 2 * xs[0] - xs
    return out


LINEAR_GESTURES = ("wave_right", "wave_left", "move_up", "move_down")


def _shape(raw):
    """Measurements of a recorded path, in hand sizes (up = positive y)."""
    n = cfg.N_POINTS
    hs = max(float(raw[1]), 1e-4)
    xs, ys = raw[2:2 + n], raw[2 + n:2 + 2 * n]
    px = (xs - xs[0]) / hs
    py = -(ys - ys[0]) / hs
    dx, dy = np.diff(px), np.diff(py)
    step = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)[step > 0.02]
    turn = abs(float(_wrap(np.diff(ang)).sum())) if len(ang) > 1 else 0.0
    path = float(step.sum())
    width, height = float(np.ptp(px)), float(np.ptp(py))
    return dict(right=float(px.max()), left=float(-px.min()), up=float(py.max()), down=float(-py.min()),
                width=width, height=height, turn=turn,
                straight=float(np.hypot(px[-1], py[-1])) / (path + _EPS),
                round=min(width, height) / max(width, height, _EPS))


def _linear_parts(label, m):
    """(main, back, along, across, word, horizontal) for the four straight gestures."""
    return {
        "wave_right": (m["right"], m["left"], m["width"], m["height"], "RIGHT", True),
        "wave_left": (m["left"], m["right"], m["width"], m["height"], "LEFT", True),
        "move_up": (m["up"], m["down"], m["height"], m["width"], "UP", False),
        "move_down": (m["down"], m["up"], m["height"], m["width"], "DOWN", False),
    }[label]


def looks_like_gesture(raw):
    """Name of the real gesture that this path CLEARLY resembles, else None.
    Used to keep clean right / left / up / down / circle movements OUT of the 'other' class."""
    m = _shape(raw)
    for label in LINEAR_GESTURES:
        if label not in cfg.GESTURES:
            continue
        main, back, along, across, _, _ = _linear_parts(label, m)
        if main >= 2.0 and main >= 2.0 * back and along >= 1.5 * across:
            return label
    if "circle" in cfg.GESTURES and m["turn"] >= 5.0 and m["round"] >= 0.6 \
            and min(m["width"], m["height"]) >= 1.5 and m["straight"] < 0.4:
        return "circle"
    return None


def check_direction_raw(label, raw):
    """Sanity-check a recorded gesture against its label.  Returns (ok, reason).

    * wave_right / wave_left / move_up / move_down: both styles are accepted, a swipe that
      stops and a natural out-and-back wave.  What counts is the BIGGEST excursion from the
      start point (a wave_right must reach clearly further right than left).  A sample that
      is only the fast RETURN stroke of a previous swipe fails.
    * circle: must be a real loop (about a full turn, roughly round, not tiny).
    * other: must NOT clearly look like one of the real gestures."""
    m = _shape(raw)
    if label in LINEAR_GESTURES:
        main, back, along, across, word, horiz = _linear_parts(label, m)
        if main < 1.0:
            why = "it mostly moved the other way (the return stroke?)" if back >= 1.0 else "movement too small"
            return False, f"it did not move {word}: {why}"
        if main < 1.3 * back:
            return False, f"the movement the other way was as big as the {word} one"
        if along < across:
            return False, "movement was not mainly " + ("sideways" if horiz else "up/down")
        if along > 0 and across / along > 0.75 and m["straight"] < 0.5 and across >= 1.5:
            return False, "that looks like a circle, not a straight movement"
    elif label == "circle":
        if m["turn"] < 4.0:
            return False, "that is not a full circle (draw a COMPLETE round loop)"
        if min(m["width"], m["height"]) < 1.2 or m["round"] < 0.45:
            return False, "the circle is too small or too flat (make it bigger and rounder)"
        if m["straight"] > 0.6:
            return False, "that is not a circle (too straight)"
    elif label == cfg.NEGATIVE_CLASS:
        g = looks_like_gesture(raw)
        if g:
            return False, f"that looks like '{g}'. For 'other' do a DIFFERENT movement"
    return True, ""


def check_direction(label, seg):
    return check_direction_raw(label, segment_to_raw(seg))
