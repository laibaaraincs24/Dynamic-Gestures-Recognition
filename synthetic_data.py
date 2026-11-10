"""
synthetic_data.py  -  PIPELINE TEST ONLY.

Generates fake hand trajectories and passes them through the SAME MotionSegmenter
and feature code as the real system, so that you can test collect -> validate ->
train -> predict without a webcam.

!!  Accuracy on this data means NOTHING about real gestures.  Never use it for the
!!  report.  Real results come only from data you record with collect_dataset.py.

NOTE: it only generates the 5 built-in gestures + other, so after you add your own gestures
use it only to check your installation, not to train.

Usage:  python synthetic_data.py --out data/synthetic_dataset.csv
        python train_model.py --csv data/synthetic_dataset.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import config as cfg
from features import segment_to_row
from motion_segmenter import MotionSegmenter

FPS = 30
# The generator only knows these built-in gestures (it ignores gestures you add yourself).
BUILTIN_LABELS = ["wave_right", "wave_left", "circle", "move_up", "move_down", "other"]


def _minjerk(tau):
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def stroke(rng, label, hs, speed=1.0, scale=1.0):
    """Return (n,2) offsets (frame-height units) and duration in seconds for one gesture."""
    n_t = lambda dur: np.linspace(0, 1, max(int(dur * FPS), 8))
    if label in ("wave_right", "wave_left", "move_up", "move_down"):
        dist = hs * rng.uniform(3.0, 5.5) * scale
        dur = rng.uniform(0.30, 0.60) / speed
        tilt = np.deg2rad(rng.uniform(-14, 14))
        # offsets are in IMAGE coordinates, where y grows DOWNWARDS -> "up" is negative y
        base = {"wave_right": 0.0, "wave_left": np.pi, "move_up": -np.pi / 2, "move_down": np.pi / 2}[label]
        a = base + tilt
        tau = n_t(dur); s = _minjerk(tau)
        wob = 0.25 * hs * np.sin(2 * np.pi * tau) * rng.uniform(0, 1)
        d = np.stack([dist * s * np.cos(a), dist * s * np.sin(a)], 1)
        d += np.stack([-wob * np.sin(a), wob * np.cos(a)], 1)
    elif label == "circle":
        r = hs * rng.uniform(1.2, 2.2) * scale
        dur = rng.uniform(0.7, 1.3) / speed
        rev = rng.uniform(0.95, 1.25)
        sign = rng.choice([-1, 1]); th0 = rng.uniform(0, 2 * np.pi)
        tau = n_t(dur)
        th = th0 + sign * 2 * np.pi * rev * (0.15 * tau + 0.85 * _minjerk(tau))
        d = np.stack([r * (np.cos(th) - np.cos(th0)), r * (np.sin(th) - np.sin(th0))], 1)
    else:  # "other": assorted unintended movements
        kind = rng.choice(["twitch", "diagonal", "zigzag", "half_arc", "up_down"])
        if kind == "twitch":
            dist = hs * rng.uniform(0.9, 1.6); dur = rng.uniform(0.25, 0.4) / speed
            a = rng.uniform(0, 2 * np.pi); s = _minjerk(n_t(dur))
            d = np.stack([dist * s * np.cos(a), dist * s * np.sin(a)], 1)
        elif kind == "diagonal":
            dist = hs * rng.uniform(2.5, 4.5) * scale; dur = rng.uniform(0.3, 0.6) / speed
            a = np.deg2rad(rng.choice([-1, 1]) * rng.uniform(30, 60) + rng.choice([0, 90, 180, 270]))
            s = _minjerk(n_t(dur))
            d = np.stack([dist * s * np.cos(a), dist * s * np.sin(a)], 1)
        elif kind == "zigzag":
            amp = hs * rng.uniform(1.0, 2.0) * scale; dur = rng.uniform(0.8, 1.5) / speed
            tau = n_t(dur); k = rng.integers(2, 4)
            d = np.stack([amp * np.sin(2 * np.pi * k * tau), 0.3 * amp * tau], 1)
        elif kind == "half_arc":
            r = hs * rng.uniform(1.2, 2.2) * scale; dur = rng.uniform(0.5, 0.9) / speed
            sign = rng.choice([-1, 1]); th0 = rng.uniform(0, 2 * np.pi); tau = n_t(dur)
            th = th0 + sign * np.pi * rng.uniform(0.4, 0.7) * _minjerk(tau)
            d = np.stack([r * (np.cos(th) - np.cos(th0)), r * (np.sin(th) - np.sin(th0))], 1)
        else:  # up then back down
            h_ = hs * rng.uniform(1.5, 3.0) * scale; dur = rng.uniform(0.6, 1.0) / speed
            tau = n_t(dur)
            d = np.stack([0.15 * h_ * np.sin(np.pi * tau), -h_ * np.sin(np.pi * tau)], 1)
    return d, dur


def make_sample(rng, label, speed=1.0, scale=1.0, noise=0.003):
    """Simulate camera frames (idle - gesture - idle) and run the real segmenter."""
    hs = rng.uniform(0.11, 0.2)
    start = np.array([rng.uniform(0.5, 1.0), rng.uniform(0.35, 0.65)])
    off, _ = stroke(rng, label, hs, speed, scale)
    idle = int(0.4 * FPS)
    path = np.vstack([np.tile(start, (idle, 1)), start + off, np.tile(start + off[-1], (idle, 1))])
    t = np.cumsum(rng.normal(1 / FPS, 0.002, len(path))).clip(min=0)
    path = path + rng.normal(0, noise, path.shape)
    seg = MotionSegmenter()
    out = None
    for ti, p in zip(t, path):
        s = seg.update(float(ti), (float(p[0]), float(p[1])), hs * rng.normal(1, 0.02))
        if s is not None and out is None:
            out = s
    return out


def make_dataset(per_class_per_session=8, sessions=None, seed=0):
    rng = np.random.default_rng(seed)
    sessions = sessions or [("ali", "s1", 1.0, 1.0, 0.003), ("ali", "s2", 1.15, 0.9, 0.004),
                            ("sara", "s1", 0.9, 1.1, 0.003), ("sara", "s2", 1.05, 1.0, 0.005),
                            ("omar", "s1", 1.2, 0.95, 0.004), ("omar", "s2", 0.95, 1.05, 0.003)]
    rows, dropped = [], 0
    for user, sess, speed, scale, noise in sessions:
        for label in BUILTIN_LABELS:
            made, attempts = 0, 0
            while made < per_class_per_session:
                attempts += 1
                if attempts > 50 * per_class_per_session:
                    raise RuntimeError(f"segmenter rejected almost every synthetic '{label}' sample")
                seg = make_sample(rng, label, speed * rng.uniform(0.9, 1.1), scale, noise)
                if seg is None:                      # the real segmenter rejected it (too slow / short)
                    dropped += 1
                    continue
                rows.append(segment_to_row(seg, label, user, sess)); made += 1
    make_dataset.dropped = dropped
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(cfg.DATA_DIR / "synthetic_dataset.csv"))
    ap.add_argument("--per-class", type=int, default=15, help="samples per class per session")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = make_dataset(args.per_class, seed=args.seed)
    out = Path(args.out); out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cfg.CSV_COLUMNS); w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} SYNTHETIC rows to {out}  (pipeline testing only!)")


if __name__ == "__main__":
    main()
