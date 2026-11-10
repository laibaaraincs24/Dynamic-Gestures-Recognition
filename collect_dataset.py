"""
collect_dataset.py  -  MEMBER 1 (Dataset & Computer Vision)

Records dynamic-gesture samples from the webcam into data/dataset.csv.

Usage
-----
    python collect_dataset.py --user ayesha --session s1

How it works
------------
1. Press a number key (1-6) to choose the gesture you are about to perform.
2. Perform the gesture: a fast, deliberate movement, then let the hand rest
   (or bring it back SLOWLY).  The motion segmenter detects the start and end
   automatically and saves ONE sample (one row of the CSV).
3. The captured path flashes on screen.  Made a mistake?  Press U to undo.

Keys:  1-6 select gesture | U undo last | P pause/resume | Q quit

One row = one gesture = 16 (x, y) points + duration + hand size (see config.py).
Use a NEW --session id every time you sit down again (different time, lighting,
distance or person).  train_model.py keeps whole sessions apart when it builds
the test set, which prevents over-optimistic accuracy.
"""
import argparse
import csv
import time
from collections import Counter

import cv2

import config as cfg
from features import LINEAR_GESTURES, check_direction, segment_to_row
from hand_tracker import HandTracker
from motion_segmenter import MotionSegmenter

TARGET_PER_CLASS = 80
GREEN, RED, YELLOW, WHITE = (60, 220, 60), (60, 60, 240), (0, 220, 255), (255, 255, 255)


def load_counts(path):
    counts = Counter()
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                counts[r["label"]] += 1
    return counts


def append_row(path, row):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cfg.CSV_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def remove_last_row(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    last = rows.pop()
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cfg.CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return last["label"]


def put(img, text, org, color=WHITE, scale=0.6, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--user", required=True, help="person performing the gestures, e.g. ayesha")
    ap.add_argument("--session", required=True, help="recording session id, e.g. s1")
    ap.add_argument("--out", default=str(cfg.DATASET_CSV))
    ap.add_argument("--camera", type=int, default=cfg.CAMERA_INDEX)
    args = ap.parse_args()

    from pathlib import Path
    out = Path(args.out)
    counts = load_counts(out)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Try --camera 1.")

    tracker = HandTracker()
    seg = MotionSegmenter()
    current = 0                       # index into cfg.GESTURES
    paused = False
    flash_path, flash_until = None, 0.0
    message, message_until, message_color = "", 0.0, GREEN
    session_count = Counter()
    t0 = time.time()

    print(__doc__)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)            # mirror: your right = image right
        t = time.time() - t0
        h, w = frame.shape[:2]
        obs = tracker.process(frame)
        if obs is not None:
            tracker.draw(frame, obs)

        if not paused:
            pos = (obs.x, obs.y) if obs else None
            finished = seg.update(t, pos, obs.hand_size if obs else None)
            if finished is not None:
                label = cfg.GESTURES[current]
                ok_dir, why = check_direction(label, finished)
                if not ok_dir:
                    # NOT saved: most often the fast return stroke of the previous swipe
                    message, message_until, message_color = (
                        f"REJECTED: {why}." + (" Return the hand SLOWLY!" if label in LINEAR_GESTURES else ""),
                        time.time() + 3.0, RED)
                else:
                    append_row(out, segment_to_row(finished, label, args.user, args.session))
                    counts[label] += 1
                    session_count[label] += 1
                    flash_path = [(x / (w / h) * w, y * h) for x, y in zip(finished.x, finished.y)]
                    flash_until = time.time() + 1.0
                    message, message_until, message_color = (
                        f"saved {label}  ({counts[label]})", time.time() + 1.5, GREEN)
                seg.hold_off(t + cfg.COLLECT_REFRACTORY_S)

        # ---- drawing
        if seg.recording:
            for (x, y) in seg.trail:
                cv2.circle(frame, (int(x / (w / h) * w), int(y * h)), 3, RED, -1)
        if flash_path and time.time() < flash_until:
            for a, b in zip(flash_path[:-1], flash_path[1:]):
                cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), GREEN, 3)

        label = cfg.GESTURES[current]
        put(frame, f"RECORDING: {label}", (10, 28), YELLOW, 0.8)
        put(frame, f"user={args.user} session={args.session}  state={seg.state}  "
                   f"speed={seg.speed:.1f}", (10, 54), WHITE, 0.5, 1)
        if paused:
            put(frame, "PAUSED", (w - 120, 28), RED, 0.8)
        if time.time() < message_until:
            put(frame, message, (10, h - 12), message_color, 0.7)
        y0 = 84
        for i, g in enumerate(cfg.GESTURES):
            col = YELLOW if i == current else WHITE
            put(frame, f"[{i+1}] {g:<11} {counts[g]:>3}/{TARGET_PER_CLASS}  (this session {session_count[g]})",
                (10, y0 + 22 * i), col, 0.5, 1)
        cv2.imshow("Dataset collector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
            seg.hold_off(t + 0.5)
        if key == ord("u"):
            if out.exists():
                lab = remove_last_row(out)
                if lab:
                    counts[lab] -= 1
                    session_count[lab] = max(0, session_count[lab] - 1)
                    message, message_until, message_color = f"removed last sample ({lab})", time.time() + 1.5, YELLOW
        if ord("1") <= key <= ord("0") + len(cfg.GESTURES):
            current = key - ord("1")
            seg.hold_off(t + 1.0)         # time to get ready

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("\nSaved to", out)
    for g in cfg.GESTURES:
        print(f"  {g:<11} total {counts[g]:>3}   this session {session_count[g]:>3}")


if __name__ == "__main__":
    main()
