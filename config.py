"""
config.py  -  SHARED CONTRACT for all three members.

Everything the three modules must agree on lives here: gesture names,
CSV columns, segmentation thresholds and the gesture -> PowerPoint key map.
Change a value here and Member 1 (data), Member 2 (ML) and Member 3 (app)
all pick it up automatically.

IMPORTANT: if you change anything in the "SEGMENTATION" or "FEATURES"
sections AFTER collecting data, re-collect (or re-extract) the dataset,
because the training data and the live app must use identical settings.
"""
from pathlib import Path

# ----------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"
DATASET_CSV = DATA_DIR / "dataset.csv"
MODEL_PATH = MODEL_DIR / "gesture_model.pkl"

# -------------------------------------------------------------- gestures
# Order matters: the number keys 1..6 in collect_dataset.py follow this order.
GESTURES = [
    "wave_right",   # swipe hand to the presenter's RIGHT
    "wave_left",    # swipe hand to the presenter's LEFT
    "circle",       # draw a circle in the air (either direction)
    "move_up",      # raise the hand upwards
    "move_down",    # lower the hand downwards
    "other",        # NEGATIVE class: ordinary, unintended hand movement
]
NEGATIVE_CLASS = "other"

# gesture -> (description shown on screen, keys sent by PyAutoGUI, min confidence)
# Edit freely. "keys" is a list: one key = press, several = hotkey combination.
# The last number = minimum confidence (0-1). SVM/KNN probabilities are often only 0.5-0.8 even for
# correct predictions, so do not set these too high.  Lower = easier to trigger (more false triggers).
GESTURE_ACTIONS = {          # default mode = ppt  (add_gesture.py adds your own gestures here)
    "wave_right": ("Next slide",                    ["right"],         0.55),
    "wave_left":  ("Previous slide",                ["left"],          0.55),
    "circle":     ("PAUSE / RESUME (black screen)", ["b"],             0.55),   # B toggles black screen
    "move_up":    ("START / RESUME slideshow",      ["shift", "f5"],   0.60),   # Shift+F5 = from current slide
    "move_down":  ("STOP slideshow (exit)",         ["esc"],           0.70),   # Esc = exit slideshow
}

# These are the keys of the default mode (PowerPoint).  Other applications (YouTube, VLC, music, ...)
# are defined in profiles.py / my_apps.json and chosen with launcher.py or  --mode NAME.

# ----------------------------------------------------------- segmentation
# A "gesture" = one continuous burst of fast hand motion.
# Speeds are in HAND-SIZES PER SECOND (wrist -> middle-finger knuckle distance),
# so the thresholds do not depend on how far you stand from the camera.
START_SPEED = 2.5        # motion starts when speed rises above this
STOP_SPEED = 1.2         # motion has stopped when speed stays below this ...
STOP_HOLD_S = 0.20       # ... for this long (seconds)
LOST_TIMEOUT_S = 0.15    # hand missing for this long ends the gesture
MIN_DURATION_S = 0.25    # shorter bursts are ignored (tracking jitter)
MAX_DURATION_S = 2.0     # longer bursts are cut off and classified anyway
MIN_TRAVEL = 1.0         # total path (in hand sizes) needed to count as a gesture
SPEED_WINDOW_S = 0.10    # speed = displacement over the last 0.1 s (robust to tracker jitter)
SMOOTH_ALPHA = 0.6       # EMA smoothing of the tracked palm centre (1 = no smoothing)

# ---------------------------------------------------------------- features
N_POINTS = 16            # every gesture is resampled to 16 (x, y) points

# ------------------------------------------------------------ CSV columns
META_COLUMNS = ["label", "user", "session", "duration", "hand_size"]
X_COLUMNS = [f"x{i}" for i in range(N_POINTS)]
Y_COLUMNS = [f"y{i}" for i in range(N_POINTS)]
CSV_COLUMNS = META_COLUMNS + X_COLUMNS + Y_COLUMNS

# --------------------------------------------------------------- live app
COOLDOWN_S = 1.2         # after an action, ignore motion for this long
RETURN_GUARD_S = 1.5     # after a swipe, the OPPOSITE swipe (the fast return of the hand) is ignored for this long
                         # (right -> left, up -> down ...).  0 = off.  Same-direction swipes are never blocked.
                         # (this also swallows the "return stroke" of a swipe)
COLLECT_REFRACTORY_S = 1.0   # same idea inside the dataset collector
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
