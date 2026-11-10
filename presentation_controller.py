"""
presentation_controller.py  -  MEMBER 3 (Real-Time Application & Integration)

Webcam -> hand landmarks -> motion segmentation -> features -> trained model
-> confidence check -> cooldown -> PowerPoint key press.

Usage
-----
    python presentation_controller.py                  # live, sends real key presses
    python presentation_controller.py --dry-run        # shows actions but sends NOTHING (safe test)
    python presentation_controller.py --armed          # start already armed
    python presentation_controller.py --mode youtube   # which application: ppt, gslides, youtube, video, vlc,
                                                       # music, reader, or your own (my_apps.json)
    python presentation_controller.py --focus          # (Windows) bring that application's window to the front
                                                       # before every key press, so no clicking is needed
    (easiest: run  python launcher.py  and pick the application from a menu)
    python presentation_controller.py --conf-offset=-0.15   # accept weaker predictions (lower every threshold)

Every decision is also printed in this terminal, e.g.
    SENT  wave_right  0.81 -> Next slide (right)
    too weak: move_up 0.62 (needs 0.80)       <- lower the threshold in config.py or use --conf-offset

Keys (in the video window)
--------------------------
    SPACE  arm / pause gesture control      N / P  manual next / previous slide (fallback)
    D      toggle debug panel               Q      quit
    1-9    switch application (mode) on the fly:  python presentation_controller.py --list-modes

The program starts PAUSED so nothing is sent to PowerPoint until you press SPACE.
Open your slideshow, click on the slide window so it has focus, then arm.
Every recognised gesture (sent or ignored) is written to logs/session_log.csv, which
you can use to compute reliability and latency for the report.
"""
import argparse
import csv
import sys
import time
import warnings
from collections import deque
from pathlib import Path

# MediaPipe's protobuf prints a harmless deprecation warning for every frame; hide it.
warnings.filterwarnings("ignore", message=".*GetPrototype.*")
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

import cv2
import joblib
import numpy as np

import config as cfg
import features as F
import profiles as profiles_mod
from hand_tracker import HandTracker
from motion_segmenter import MotionSegmenter

GREEN, RED, YELLOW, WHITE, GREY = (60, 220, 60), (60, 60, 240), (0, 220, 255), (255, 255, 255), (170, 170, 170)


def put(img, text, org, color=WHITE, scale=0.6, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def decide(probs, classes, conf_offset=0.0):
    """Turn class probabilities into a decision.
    Returns (gesture, confidence, outcome) with outcome in
    {'send', 'ignored_other', 'ignored_low_conf'}."""
    idx = int(np.argmax(probs))
    gesture, conf = classes[idx], float(probs[idx])
    if gesture == cfg.NEGATIVE_CLASS or gesture not in cfg.GESTURE_ACTIONS:
        return gesture, conf, "ignored_other"
    if conf < cfg.GESTURE_ACTIONS[gesture][2] + conf_offset:
        return gesture, conf, "ignored_low_conf"
    return gesture, conf, "send"


OPPOSITE = {"wave_right": "wave_left", "wave_left": "wave_right", "move_up": "move_down", "move_down": "move_up"}


def is_return_stroke(gesture, last_gesture, last_t, now, guard):
    """True if `gesture` is the opposite of the swipe that was just sent, i.e. the hand coming back."""
    return bool(guard > 0 and last_gesture is not None and OPPOSITE.get(gesture) == last_gesture
                and now - last_t < guard)


def shape_ok(gesture, segment):
    """Live safety net: a swipe the model calls wave_left must REALLY have gone further left than right
    (same rule the recorder used for the training data).  Catches the hand coming back being read as a swipe."""
    if gesture not in F.LINEAR_GESTURES:
        return True, ""
    return F.check_direction(gesture, segment)


def focus_window(title_part) -> bool:
    """Windows only: bring the window whose title contains `title_part` (e.g. "PowerPoint", "YouTube")
    to the front.  Returns True if a window was found and activated."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if title_part.lower() in buf.value.lower():
                    found.append((hwnd, buf.value))
        return True

    user32.EnumWindows(_enum, 0)
    if not found:
        return False
    # prefer the running slideshow window over the editing window
    found.sort(key=lambda item: 0 if "Slide Show" in item[1] else 1)
    hwnd = found[0][0]
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)                 # SW_RESTORE
    user32.keybd_event(0x12, 0, 0, 0)              # tap ALT: lets SetForegroundWindow succeed
    user32.SetForegroundWindow(hwnd)
    user32.keybd_event(0x12, 0, 2, 0)
    return True


class KeySender:
    """Sends keys with PyAutoGUI (or just prints in dry-run mode)."""

    def __init__(self, dry_run, focus=False):
        self.dry_run = dry_run
        self.focus = focus                 # bring the target window forward before each key press
        self.focus_title = None            # set per mode (see profiles.py)
        self._warned_focus = False
        self.pg = None
        if not dry_run:
            import pyautogui
            pyautogui.PAUSE = 0
            pyautogui.FAILSAFE = True      # slam the mouse into a screen corner to abort
            self.pg = pyautogui

    def send(self, keys):
        if self.dry_run:
            print(f"   [dry-run] would press {'+'.join(keys)}")
            return
        if self.focus and self.focus_title:
            if focus_window(self.focus_title):
                time.sleep(0.08)               # give Windows a moment to switch windows
            elif not self._warned_focus:
                print(f"   (!) --focus: no window with '{self.focus_title}' in its title was found. "
                      "Keys go to whichever window has focus.")
                self._warned_focus = True
        if len(keys) == 1:
            self.pg.press(keys[0])
        else:
            self.pg.hotkey(*keys)


def fmt_probs(classes, probs, n=3):
    top = sorted(zip(classes, probs), key=lambda kv: -kv[1])[:n]
    return " | ".join(f"{c} {p:.2f}" for c, p in top)


class EventLog:
    FIELDS = ["time", "gesture", "confidence", "outcome", "action", "inference_ms", "end_to_action_ms"]

    def __init__(self, path):
        path.parent.mkdir(exist_ok=True)
        new = not path.exists()
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if new:
            self.w.writeheader()

    def write(self, **kw):
        kw.setdefault("time", time.strftime("%H:%M:%S"))
        self.w.writerow({k: kw.get(k, "") for k in self.FIELDS})
        self.f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default=str(cfg.MODEL_PATH))
    ap.add_argument("--camera", type=int, default=cfg.CAMERA_INDEX)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--armed", action="store_true")
    ap.add_argument("--cooldown", type=float, default=cfg.COOLDOWN_S)
    ap.add_argument("--conf-offset", type=float, default=0.0,
                    help="add to every confidence threshold (e.g. +0.1 = stricter)")
    ap.add_argument("--focus", "--focus-ppt", dest="focus", action="store_true",
                    help="(Windows) bring the target application's window to the front before each key press")
    ap.add_argument("--return-guard", type=float, default=cfg.RETURN_GUARD_S,
                    help="seconds during which the OPPOSITE swipe (hand coming back) is ignored; 0 = off")
    ap.add_argument("--no-shape-check", action="store_true",
                    help="do not double-check swipe direction with the shape rule")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--mode", default="ppt", help="application to control (see --list-modes). Default: ppt")
    ap.add_argument("--list-modes", action="store_true", help="show the available modes and exit")
    args = ap.parse_args()

    profiles = profiles_mod.all_profiles()
    mode_names = list(profiles)
    if args.list_modes:
        for i, n in enumerate(mode_names, 1):
            print(f"{i}) {n:<9} {profiles[n]['title']}")
        return
    if args.mode not in profiles:
        raise SystemExit(f"Unknown mode '{args.mode}'. Available: {', '.join(mode_names)}")

    if not Path(args.model).exists():
        raise SystemExit(f"Model not found: {args.model}\nRun train_model.py first.")
    bundle = joblib.load(args.model)
    if list(bundle.get("feature_names", [])) != list(F.FEATURE_NAMES):
        raise SystemExit("This model was trained with an OLDER version of the features.\n"
                         "Run:  python train_model.py --csv data\\dataset_clean.csv   and then start again.")
    model, classes = bundle["model"], list(bundle["classes"])
    print(f"Loaded {bundle['model_name']} (classes: {classes})")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Try --camera 1.")

    tracker, seg = HandTracker(), MotionSegmenter()
    keys = KeySender(args.dry_run, args.focus)
    mode = args.mode

    def apply_mode(name):
        nonlocal mode
        mode = name
        cfg.GESTURE_ACTIONS = profiles_mod.actions_for(name, profiles)
        keys.focus_title = profiles[name].get("focus")
        print(f"\nMODE: {name}  ({profiles[name]['title']})")
        for g, (desc, key_list, conf) in cfg.GESTURE_ACTIONS.items():
            print(f"   {g:<11} -> {desc}  [{'+'.join(key_list)}]")

    apply_mode(mode)
    log = None if args.no_log else EventLog(cfg.LOG_DIR / "session_log.csv")

    armed = args.armed
    debug = True
    last_text, last_color, last_until = "", WHITE, 0.0
    last_probs = None
    cooldown_until = 0.0
    last_sent, last_sent_t = None, 0.0
    fps_hist = deque(maxlen=20)
    t0, prev_frame_t = time.time(), time.time()

    def do_action(gesture, conf, infer_ms, end_t):
        desc, key_list, _ = cfg.GESTURE_ACTIONS[gesture]
        keys.send(key_list)
        lat = (time.time() - t0 - end_t) * 1000
        if log:
            log.write(gesture=gesture, confidence=f"{conf:.3f}", outcome="sent", action=desc,
                      inference_ms=f"{infer_ms:.2f}", end_to_action_ms=f"{lat:.0f}")
        return desc

    print(__doc__)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = time.time()
        t = now - t0
        fps_hist.append(now - prev_frame_t); prev_frame_t = now
        h, w = frame.shape[:2]

        obs = tracker.process(frame)
        if obs is not None:
            tracker.draw(frame, obs)
        finished = seg.update(t, (obs.x, obs.y) if obs else None, obs.hand_size if obs else None)

        if finished is not None and armed:
            ts = time.perf_counter()
            x = F.features_from_segment(finished).reshape(1, -1)
            probs = model.predict_proba(x)[0]
            infer_ms = (time.perf_counter() - ts) * 1000
            gesture, conf, outcome = decide(probs, classes, args.conf_offset)
            last_probs = dict(zip(classes, probs))
            stamp = time.strftime("%H:%M:%S")
            if outcome == "ignored_other":
                print(f"[{stamp}] ignored: model thinks this is '{gesture}' ({conf:.2f})   [{fmt_probs(classes, probs)}]")
                last_text, last_color = f"ignored: {gesture} {conf:.2f}", GREY
                if log:
                    log.write(gesture=gesture, confidence=f"{conf:.3f}", outcome=outcome, inference_ms=f"{infer_ms:.2f}")
            elif outcome == "ignored_low_conf":
                need = cfg.GESTURE_ACTIONS[gesture][2] + args.conf_offset
                print(f"[{stamp}] too weak: {gesture} {conf:.2f} (needs {need:.2f})   [{fmt_probs(classes, probs)}]")
                last_text, last_color = f"low confidence: {gesture} {conf:.2f} (needs {need:.2f})", YELLOW
                if log:
                    log.write(gesture=gesture, confidence=f"{conf:.3f}", outcome=outcome,
                              inference_ms=f"{infer_ms:.2f}")
            elif not args.no_shape_check and not shape_ok(gesture, finished)[0]:
                why = shape_ok(gesture, finished)[1]
                print(f"[{stamp}] ignored: model said '{gesture}' {conf:.2f} but the movement does not match ({why})")
                last_text, last_color = f"ignored {gesture}: {why}", GREY
                if log:
                    log.write(gesture=gesture, confidence=f"{conf:.3f}", outcome="ignored_shape",
                              inference_ms=f"{infer_ms:.2f}")
            elif is_return_stroke(gesture, last_sent, last_sent_t, t, args.return_guard):
                print(f"[{stamp}] ignored: '{gesture}' {conf:.2f} looks like the hand COMING BACK after '{last_sent}'")
                last_text, last_color = f"ignored return stroke ({gesture})", GREY
                if log:
                    log.write(gesture=gesture, confidence=f"{conf:.3f}", outcome="ignored_return",
                              inference_ms=f"{infer_ms:.2f}")
            else:
                desc = do_action(gesture, conf, infer_ms, finished.t[-1])
                last_sent, last_sent_t = gesture, t
                print(f"[{stamp}] SENT  {gesture} {conf:.2f} -> {desc} ({'+'.join(cfg.GESTURE_ACTIONS[gesture][1])})")
                last_text, last_color = f"{gesture} {conf:.2f}  ->  {desc}", GREEN
                cooldown_until = t + args.cooldown
                seg.hold_off(cooldown_until)
            last_until = now + 2.5
        elif finished is not None:
            last_text, last_color, last_until = "(gesture seen, control is PAUSED)", GREY, now + 1.5

        # ---- HUD
        fps = 1.0 / (sum(fps_hist) / len(fps_hist)) if fps_hist else 0
        status, scol = ("ARMED", GREEN) if armed else ("PAUSED  (press SPACE)", RED)
        put(frame, f"Gesture control: {status}", (10, 26), scol, 0.7)
        put(frame, f"Mode: {profiles[mode]['title']}", (10, h - 40), YELLOW, 0.5, 1)
        if t < cooldown_until:
            put(frame, f"cooldown {cooldown_until - t:.1f}s", (10, 52), YELLOW, 0.55)
        if now < last_until:
            put(frame, last_text, (10, h - 14), last_color, 0.65)
        if seg.recording:
            for (x, y) in seg.trail:
                cv2.circle(frame, (int(x / (w / h) * w), int(y * h)), 3, RED, -1)
        if debug:
            put(frame, f"{fps:4.0f} FPS | hand={'yes' if obs else 'no'} | {seg.state} | "
                       f"speed {seg.speed:4.1f} (start>{seg.start_speed})", (10, 78), WHITE, 0.45, 1)
            if last_probs:
                for i, (c, p) in enumerate(sorted(last_probs.items(), key=lambda kv: -kv[1])):
                    cv2.rectangle(frame, (w - 190, 12 + 22 * i), (w - 190 + int(150 * p), 26 + 22 * i), GREEN, -1)
                    put(frame, f"{c} {p:.2f}", (w - 188, 25 + 22 * i), WHITE, 0.42, 1)
        cv2.imshow("Gesture presentation controller", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            armed = not armed
            seg.hold_off(t + 0.5)
        elif k == ord("d"):
            debug = not debug
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(mode_names):
            apply_mode(mode_names[k - ord("1")])           # switch application on the fly
            last_text, last_color, last_until = f"mode: {profiles[mode]['title']}", WHITE, now + 2.0
            seg.hold_off(t + 0.5)
        elif k == ord("n"):
            keys.send(["right"]); last_text, last_color, last_until = "manual: next slide", WHITE, now + 1.2
        elif k == ord("p"):
            keys.send(["left"]); last_text, last_color, last_until = "manual: previous slide", WHITE, now + 1.2

    tracker.close(); cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
