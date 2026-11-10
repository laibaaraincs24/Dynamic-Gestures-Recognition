"""
Run from the project folder:   python -m unittest discover -s tests -v
Tests the whole non-camera pipeline on SYNTHETIC trajectories.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as cfg                      # noqa: E402
import features as F                      # noqa: E402
import profiles                           # noqa: E402
from motion_segmenter import MotionSegmenter   # noqa: E402
from synthetic_data import make_dataset, make_sample, FPS, BUILTIN_LABELS   # noqa: E402


def feed(seg, points, hs=0.15, t0=0.0):
    out = []
    for i, p in enumerate(points):
        s = seg.update(t0 + i / FPS, None if p is None else (p[0], p[1]), hs)
        if s is not None:
            out.append(s)
    return out


class SegmenterTests(unittest.TestCase):
    def test_still_hand_with_jitter_gives_nothing(self):
        rng = np.random.default_rng(1)
        pts = [(0.8 + rng.normal(0, 0.003), 0.5 + rng.normal(0, 0.003)) for _ in range(150)]
        self.assertEqual(feed(MotionSegmenter(), pts), [])

    def test_fast_swipe_gives_one_segment_going_right(self):
        pts = [(0.8, 0.5)] * 10 + [(0.8 + 0.6 * s, 0.5) for s in np.linspace(0, 1, 12)] + [(1.4, 0.5)] * 15
        segs = feed(MotionSegmenter(), pts)
        self.assertEqual(len(segs), 1)
        self.assertGreater(segs[0].x[-1] - segs[0].x[0], 0.3)

    def test_slow_return_stroke_is_ignored(self):
        fast = [(0.8 + 0.6 * s, 0.5) for s in np.linspace(0, 1, 12)]
        slow_back = [(1.4 - 0.6 * s, 0.5) for s in np.linspace(0, 1, 90)]     # 3 seconds
        segs = feed(MotionSegmenter(), [(0.8, 0.5)] * 10 + fast + [(1.4, 0.5)] * 10 + slow_back)
        self.assertEqual(len(segs), 1)

    def test_hold_off_blocks_gestures(self):
        seg = MotionSegmenter()
        seg.hold_off(100.0)
        pts = [(0.8, 0.5)] * 10 + [(0.8 + 0.6 * s, 0.5) for s in np.linspace(0, 1, 12)] + [(1.4, 0.5)] * 15
        self.assertEqual(feed(seg, pts), [])

    def test_hand_lost_ends_gesture(self):
        pts = [(0.8, 0.5)] * 10 + [(0.8 + 0.6 * s, 0.5) for s in np.linspace(0, 1, 14)] + [None] * 10
        self.assertEqual(len(feed(MotionSegmenter(), pts)), 1)


class FeatureTests(unittest.TestCase):
    def feats(self, label, seed=0):
        rng = np.random.default_rng(seed)
        seg = None
        while seg is None:
            seg = make_sample(rng, label)
        return dict(zip(F.FEATURE_NAMES, F.features_from_segment(seg)))

    def test_directions(self):
        self.assertGreater(self.feats("wave_right")["net_dx"], 2)
        self.assertLess(self.feats("wave_left")["net_dx"], -2)
        self.assertGreater(self.feats("move_up")["net_dy"], 2)      # up is positive
        self.assertLess(self.feats("move_down")["net_dy"], -2)

    def test_circle_turns_about_360_degrees(self):
        for seed in range(5):
            f = self.feats("circle", seed)
            self.assertGreater(f["turn_abs"], 4.5)                  # > ~260 deg
            self.assertLess(f["straightness"], 0.6)

    def test_feature_vector_length(self):
        rng = np.random.default_rng(0)
        seg = None
        while seg is None:
            seg = make_sample(rng, "circle")
        self.assertEqual(len(F.features_from_segment(seg)), len(F.FEATURE_NAMES))


class DirectionCheckTests(unittest.TestCase):
    def sample(self, label, seed=0):
        rng = np.random.default_rng(seed)
        seg = None
        while seg is None:
            seg = make_sample(rng, label)
        return seg

    def test_correct_samples_pass(self):
        for label in ("wave_right", "wave_left", "move_up", "move_down", "circle"):
            for seed in range(8):
                ok, why = F.check_direction(label, self.sample(label, seed))
                self.assertTrue(ok, f"{label} seed {seed}: {why}")

    def test_wrong_direction_is_rejected(self):
        for have, claimed in (("wave_left", "wave_right"), ("wave_right", "wave_left"),
                              ("move_down", "move_up"), ("move_up", "move_down")):
            ok, _ = F.check_direction(claimed, self.sample(have))
            self.assertFalse(ok, f"{have} recorded as {claimed} should be rejected")

    def test_out_and_back_and_straight_circle_rejected(self):
        ok, _ = F.check_direction("wave_right", self.sample("circle"))
        self.assertFalse(ok)
        ok, _ = F.check_direction("circle", self.sample("wave_right"))
        self.assertFalse(ok)


class OutAndBackTests(unittest.TestCase):
    @staticmethod
    def raw_from(px, py, hs=0.15):
        n = cfg.N_POINTS
        t = np.linspace(0, 1, len(px)); tt = np.linspace(0, 1, n)
        xs = 0.8 + np.interp(tt, t, px) * hs
        ys = 0.5 - np.interp(tt, t, py) * hs            # image y grows downwards
        return np.concatenate([[0.9, hs], xs, ys])

    def test_right_and_back_wave_is_wave_right(self):
        raw = self.raw_from([0, 1.5, 3, 1.5, 0.1], [0, 0, 0, 0, 0])
        self.assertTrue(F.check_direction_raw("wave_right", raw)[0])
        self.assertFalse(F.check_direction_raw("wave_left", raw)[0])

    def test_left_and_back_wave_is_wave_left(self):
        raw = self.raw_from([0, -1.5, -3, -1.5, -0.1], [0, 0, 0, 0, 0])
        self.assertTrue(F.check_direction_raw("wave_left", raw)[0])
        self.assertFalse(F.check_direction_raw("wave_right", raw)[0])

    def test_up_and_back_and_down_and_back(self):
        up = self.raw_from([0] * 5, [0, 1.5, 3, 1.5, 0.1])
        down = self.raw_from([0] * 5, [0, -1.5, -3, -1.5, -0.1])
        self.assertTrue(F.check_direction_raw("move_up", up)[0])
        self.assertFalse(F.check_direction_raw("move_down", up)[0])
        self.assertTrue(F.check_direction_raw("move_down", down)[0])

    def test_pure_return_stroke_or_tiny_motion_rejected(self):
        tiny = self.raw_from([0, 0.2, 0.4, 0.2, 0], [0] * 5)
        self.assertFalse(F.check_direction_raw("wave_right", tiny)[0])

    def test_extreme_features_tell_directions_apart(self):
        names = F.FEATURE_NAMES
        r = F.features_from_raw(self.raw_from([0, 1.5, 3, 1.5, 0.1], [0] * 5))
        l = F.features_from_raw(self.raw_from([0, -1.5, -3, -1.5, -0.1], [0] * 5))
        self.assertGreater(r[names.index("x_max")], 2.5)
        self.assertLess(l[names.index("x_min")], -2.5)


class OtherClassTests(unittest.TestCase):
    """'other' must never contain clean copies of the real gestures."""
    raw_from = staticmethod(OutAndBackTests.raw_from)

    def clean_sample(self, label, seed=0):
        rng = np.random.default_rng(seed)
        seg = None
        while seg is None:
            seg = make_sample(rng, label)
        return F.segment_to_raw(seg)

    def test_clean_gestures_are_rejected_as_other(self):
        for label in ("wave_right", "wave_left", "move_up", "move_down", "circle"):
            for seed in range(6):
                ok, why = F.check_direction_raw("other", self.clean_sample(label, seed))
                self.assertFalse(ok, f"clean {label} (seed {seed}) was accepted as 'other'")

    def test_real_other_movements_are_accepted(self):
        t = np.linspace(0, 1, 17)
        cases = {
            "twitch": (0.8 * np.sin(np.pi * t), 0.3 * np.sin(np.pi * t)),
            "diagonal_45": (3 * t, 3 * t),
            "zigzag": (1.5 * np.sin(2 * np.pi * 2 * t), 0.2 * t),
            "half_arc": (1.8 * (1 - np.cos(np.pi * t * 0.6)), 1.8 * np.sin(np.pi * t * 0.6)),
            "tiny_wobble": (0.4 * np.sin(6 * t), 0.4 * np.cos(6 * t)),
        }
        for name, (px, py) in cases.items():
            ok, why = F.check_direction_raw("other", self.raw_from(px, py))
            self.assertTrue(ok, f"{name} should be fine as 'other': {why}")

    def test_circle_must_be_a_real_full_loop(self):
        t = np.linspace(0, 1, 17)
        full = self.raw_from(1.8 * (np.cos(2 * np.pi * t) - 1), 1.8 * np.sin(2 * np.pi * t))
        half = self.raw_from(1.8 * (1 - np.cos(np.pi * t)), 1.8 * np.sin(np.pi * t))
        self.assertTrue(F.check_direction_raw("circle", full)[0])
        self.assertFalse(F.check_direction_raw("circle", half)[0])
        self.assertFalse(F.check_direction_raw("circle", self.raw_from(3 * t, 0 * t))[0])


class ProfileTests(unittest.TestCase):
    def test_presets_cover_all_gestures_with_valid_keys(self):
        real = [g for g in cfg.GESTURES if g != cfg.NEGATIVE_CLASS and g in profiles._BASE]
        for name in profiles.PRESETS:
            acts = profiles.actions_for(name, profiles.all_profiles(Path("nonexistent.json")))
            for g in real:
                self.assertIn(g, acts, f"{name} has no action for {g}")
                profiles.parse_keys("+".join(acts[g][1]))

    def test_modes_change_keys_only(self):
        p = profiles.all_profiles(Path("nonexistent.json"))
        self.assertEqual(profiles.actions_for("ppt", p)["wave_right"][1], ["right"])
        self.assertEqual(profiles.actions_for("youtube", p)["wave_right"][1], ["l"])
        self.assertEqual(profiles.actions_for("music", p)["circle"][1], ["playpause"])

    def test_parse_keys(self):
        self.assertEqual(profiles.parse_keys("Ctrl+L"), ["ctrl", "l"])
        self.assertEqual(profiles.parse_keys("shift+f5"), ["shift", "f5"])
        for bad in ("", "banana", "ctrl+"):
            with self.assertRaises(ValueError):
                profiles.parse_keys(bad)

    def test_custom_app_and_disabled_gesture(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "my_apps.json"
            profiles.save_custom("demo", {"title": "Demo", "launch": None, "focus": None, "actions": {
                "wave_right": ["Go", ["pagedown"], 0.6], "circle": None}}, f)
            p = profiles.all_profiles(f)
            acts = profiles.actions_for("demo", p)
            self.assertEqual(acts["wave_right"][1], ["pagedown"])
            self.assertNotIn("circle", acts)                 # disabled, must NOT fall back to the PPT key
            self.assertTrue(p["demo"]["custom"])

    def test_decide_uses_selected_mode(self):
        import presentation_controller as pc
        old = cfg.GESTURE_ACTIONS
        try:
            cfg.GESTURE_ACTIONS = profiles.actions_for("youtube", profiles.all_profiles(Path("nonexistent.json")))
            classes = list(cfg.GESTURES)
            p = np.zeros(len(classes)); p[classes.index("circle")] = 1.0
            g, c, outcome = pc.decide(p, classes)
            self.assertEqual((g, outcome), ("circle", "send"))
            self.assertEqual(cfg.GESTURE_ACTIONS["circle"][1], ["k"])
        finally:
            cfg.GESTURE_ACTIONS = old


class ReturnGuardTests(unittest.TestCase):
    def test_opposite_swipe_is_ignored_only_shortly_after(self):
        import presentation_controller as pc
        self.assertTrue(pc.is_return_stroke("wave_left", "wave_right", 10.0, 10.8, 1.5))
        self.assertTrue(pc.is_return_stroke("move_down", "move_up", 10.0, 11.0, 1.5))
        self.assertFalse(pc.is_return_stroke("wave_left", "wave_right", 10.0, 12.0, 1.5))     # later: a real command
        self.assertFalse(pc.is_return_stroke("wave_right", "wave_right", 10.0, 10.5, 1.5))    # same direction again
        self.assertFalse(pc.is_return_stroke("circle", "wave_right", 10.0, 10.5, 1.5))
        self.assertFalse(pc.is_return_stroke("wave_left", None, 0.0, 10.5, 1.5))
        self.assertFalse(pc.is_return_stroke("wave_left", "wave_right", 10.0, 10.5, 0))       # guard off


class LiveShapeCheckTests(unittest.TestCase):
    def test_wrong_direction_swipe_is_blocked_right_one_passes(self):
        import presentation_controller as pc
        rng = np.random.default_rng(5)
        seg = None
        while seg is None:
            seg = make_sample(rng, "wave_right")
        self.assertTrue(pc.shape_ok("wave_right", seg)[0])
        self.assertFalse(pc.shape_ok("wave_left", seg)[0])      # model said left, hand went right
        self.assertTrue(pc.shape_ok("circle", seg)[0])           # only the 4 straight gestures are checked


class EndToEndTests(unittest.TestCase):
    def test_train_and_predict(self):
        import csv
        import joblib
        import train_model
        import presentation_controller as pc

        rows = make_dataset(per_class_per_session=10, seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv_path = tmp / "d.csv"
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cfg.CSV_COLUMNS)
                w.writeheader(); w.writerows(rows)
            old = (cfg.RESULTS_DIR, cfg.MODEL_DIR, cfg.MODEL_PATH, cfg.GESTURES, cfg.GESTURE_ACTIONS)
            cfg.GESTURES = list(BUILTIN_LABELS)      # tests must not depend on gestures you added
            cfg.GESTURE_ACTIONS = {k: v for k, v in cfg.GESTURE_ACTIONS.items() if k in BUILTIN_LABELS}
            cfg.RESULTS_DIR, cfg.MODEL_DIR, cfg.MODEL_PATH = tmp / "r", tmp / "m", tmp / "m" / "g.pkl"
            sys.argv = ["train_model.py", "--csv", str(csv_path)]
            try:
                train_model.main()
                bundle = joblib.load(cfg.MODEL_PATH)
                self.assertTrue((cfg.RESULTS_DIR / "model_comparison.csv").exists())
                self.assertTrue((cfg.RESULTS_DIR / "confusion_SVM.png").exists())
            finally:
                cfg.RESULTS_DIR, cfg.MODEL_DIR, cfg.MODEL_PATH, cfg.GESTURES, cfg.GESTURE_ACTIONS = old

            # "live" prediction of fresh swipes through the real segmenter
            rng = np.random.default_rng(99)
            hits = 0
            for label in ("wave_right", "wave_left", "circle", "move_up", "move_down"):
                seg = None
                while seg is None:
                    seg = make_sample(rng, label)
                x = F.features_from_segment(seg).reshape(1, -1)
                probs = bundle["model"].predict_proba(x)[0]
                gesture, conf, outcome = pc.decide(probs, bundle["classes"])
                hits += gesture == label
            self.assertGreaterEqual(hits, 4)

    def test_decide_thresholds(self):
        import presentation_controller as pc
        classes = list(cfg.GESTURES)
        p = np.zeros(len(classes)); p[classes.index("wave_right")] = 0.9; p[0] = 0.9
        self.assertEqual(pc.decide(p / p.sum(), classes)[2], "send")
        weak = np.full(len(classes), 0.1); weak[classes.index("move_down")] = 0.5
        self.assertEqual(pc.decide(weak / weak.sum(), classes)[2], "ignored_low_conf")
        other = np.zeros(len(classes)); other[classes.index("other")] = 1.0
        self.assertEqual(pc.decide(other, classes)[2], "ignored_other")


if __name__ == "__main__":
    unittest.main()
