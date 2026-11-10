# Step-by-step guide: Dynamic Gesture-Controlled Presentation System

From setup, to data, to training, to controlling PowerPoint, to the report and viva.

---

## 0. What changed from your proposal

Your proposal classified **static poses** (open palm, fist, thumbs up, peace sign) from **one frame**
(42 features = 21 landmarks x 2). This version classifies **dynamic gestures**: the *movement path* of the
hand over about half a second to one second.

| | Original (static) | Now (dynamic) |
|---|---|---|
| What is classified | one frame, hand shape | one gesture = a path in time |
| Landmarks used | all 21 (42 features) | palm centre (mean of landmarks 0, 5, 9, 13, 17) tracked over time |
| Sample (CSV row) | 42 numbers + label | 16 (x, y) points + duration + hand size + label, then ~47 engineered features |
| Classes | 4 poses | `wave_right`, `wave_left`, `circle`, `move_up`, `move_down` + **`other`** |
| New problem | none | *when does a gesture start and end?* -> `motion_segmenter.py` |
| ML models | KNN, Random Forest, SVM | **unchanged**: KNN, Random Forest, SVM |
| Evaluation | accuracy, P/R/F1, confusion matrices | **unchanged** (plus session-based test split) |

| Gesture | Default PowerPoint action (edit in `config.py`) |
|---|---|
| Wave right (left-right hand movement) | Next slide (`Right`) |
| Wave left (left-right hand movement) | Previous slide (`Left`) |
| Circle in the air | **Pause / resume**: black screen on/off (`B`) |
| Move hand up | **Start / resume** slideshow from the current slide (`Shift+F5`) |
| Move hand down | **Stop**: exit slideshow (`Esc`) |
| Anything else (`other`) | nothing, deliberately ignored |

Why an `other` class? A presenter's hand moves all the time (gesturing, scratching, pointing).
A model that only knows 5 gestures would force every movement into one of them. `other` lets it say "not a command".

---

## 1. Project layout and who owns what

```
add_gesture.py             adds/removes a gesture in config.py for you
config.py                  SHARED CONTRACT (gesture names, CSV columns, thresholds, key map)
hand_tracker.py            MediaPipe wrapper                         (shared)
motion_segmenter.py        detects gesture start / end               (shared)
features.py                trajectory -> feature vector              (shared)

collect_dataset.py         Member 1   webcam recorder
validate_dataset.py        Member 1   dataset checks + plots
train_model.py             Member 2   KNN / RF / SVM, evaluation, saves gesture_model.pkl
presentation_controller.py Member 3   live app -> PowerPoint
evaluate_live_log.py       Member 3   response-time / reliability summary

synthetic_data.py          fake data for testing the pipeline ONLY
tests/test_pipeline.py     automatic tests
```

| Member | Module | Core deliverables | Also helps with (equal workload) |
|---|---|---|---|
| 1 | Data & computer vision | `collect_dataset.py`, `dataset.csv`, `dataset_report.md`, methodology | tests live gesture recognition; reviews `features.py` |
| 2 | ML & evaluation | `train_model.py`, `gesture_model.pkl`, graphs, tables | validates live predictions against the log; reviews segmenter thresholds |
| 3 | Application | `presentation_controller.py`, demo, latency tests | tests the dataset (runs `validate_dataset.py` on others' data); compares model outputs |

`motion_segmenter.py` and `features.py` are shared: **all three** should be able to explain them, because they are
the heart of the dynamic approach. Each member writes their own module documentation and their report/presentation section.

---

## 2. Setup (everyone, ~20 minutes)

You need **Python 3.9 - 3.12** (MediaPipe 0.10.14 has no Python 3.13 build; 3.11 is a safe choice).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v       # all tests should say OK
```

macOS: allow camera access for your terminal / VS Code, and Accessibility access for PyAutoGUI
(System Settings -> Privacy & Security).

### Smoke test without a webcam (optional, 2 minutes)
```bash
python synthetic_data.py --out data/synthetic_dataset.csv
python validate_dataset.py --csv data/synthetic_dataset.csv
python train_model.py --csv data/synthetic_dataset.csv
```
This proves your installation works. **Synthetic accuracy is meaningless. Do not put it in the report.**
Delete `models/gesture_model.pkl` and `results/*` before real training so old synthetic files cannot be mistaken for real ones.

---

## 2b. Adding your own gesture (one command)

```bash
python add_gesture.py --list                                   # show gestures and their number keys
python add_gesture.py zigzag --label "Laser pointer" --keys ctrl+l --conf 0.75
python add_gesture.py --remove zigzag                          # undo
```
It edits `config.py` for you (backup: `config.py.bak`). Then record ~80 examples with `collect_dataset.py`
(press the new number key), run `validate_dataset.py`, then `train_model.py`, then test with `--dry-run`.
Up to 9 gestures (number keys 1-9). Tips: give each gesture a clearly different path shape; keep `other` last;
move any old samples of that movement out of `other`; never change segmentation thresholds after recording.

---

## 3. Step 1: agree the contract (Day 1, together)

Open `config.py` and agree on: the six gesture names, the key mapping, `N_POINTS = 16`, the CSV columns.
Put the repo on GitHub, one module per member, work on branches, review each other's pull requests.
**If anyone changes the segmentation thresholds or `N_POINTS` after data collection, the data must be re-collected.**

---

## 4. Step 2: collect the dataset (Member 1 leads, everyone records)

### Target
About **80 samples per class x 6 classes = 480**, from **at least 4 sessions** and **at least 2 people**
(ideal: 3 people x 2 sessions). A *session* = one sitting; use a new session id whenever time, lighting, distance or person changes.

```bash
python collect_dataset.py --user ayesha --session s1
```

Keys: `1`-`6` choose the gesture, `U` undo last, `P` pause, `Q` quit. The collector saves one sample automatically each time
you finish a gesture, and flashes the captured path in green.

### Two accepted styles (important)
Both are fine, mix them if you like: (a) a **swipe that stops** (stroke, freeze 1 s, slow return), or (b) a natural **out-and-back wave**
(go right and come straight back in one smooth movement). What counts is the **biggest movement**: for `wave_right`
the hand must go clearly further to the right than to the left. A sample that is only a fast return stroke is rejected by
the recorder (red `REJECTED` message) and by `validate_dataset.py`.

### How to perform the gestures (rules everybody must follow)
- Sit or stand **0.5-1.5 m** from the camera, whole hand visible, palm toward the camera, good front lighting.
- **Fast and deliberate**: a stroke of roughly 30-50 cm lasting 0.3-0.6 s. Then **stop**.
- **Wave right/left**: swipe horizontally. **Move up/down**: vertical stroke. **Circle**: about 20-30 cm across in about 1 s, either direction.
- **The return stroke rule**: after a swipe, bring your hand back **slowly** (or drop it out of view). Slow movement
  is ignored by design. If a fast return gets captured, press `U`.
- In the screen you see a **mirror image**: your right = right side of the screen. Tell everyone to think "my right".
- Vary: distance, hand height, speed, tilt of the stroke (a bit diagonal is fine), lighting, wearing/not wearing sleeves, left and right hand.

### The `other` class (just as important)
The recorder now REFUSES an `other` sample that clearly looks like a real gesture (a clean swipe, up/down or full circle),
with a red message. That keeps the five real gestures from being learned as "ignore". Likewise a `circle` must be a
complete round loop. `validate_dataset.py --clean` applies the same rules to data you already recorded.

Record the things a presenter does that must NOT trigger anything: waving hello, scratching, adjusting glasses, pointing
at the screen, talking with hands, reaching for a bottle, small twitches, diagonal swipes, half circles, back-and-forth waving, up-and-down bobbing.
If `other` is too clean, the app will fire on every natural movement.

### Validate (Member 1)
```bash
python validate_dataset.py
```
Read `results/dataset_report.md` (counts, warnings) and look at `results/trajectories.png`:
each panel overlays all samples of one gesture. `wave_right` should be a bundle of lines pointing right, `circle` a bundle of loops, and so on.
A stray line pointing the wrong way is a mislabeled sample. Delete it or use `--clean`, which writes `data/dataset_clean.csv`
(then pass `--csv data/dataset_clean.csv` to training).

**Dataset documentation to write (Member 1):** gestures and definitions, number of people/sessions, camera, resolution, lighting,
distances, how a sample is defined (segmenter), the CSV columns, class balance, known weaknesses.

---

## 5. Step 3: train and evaluate (Member 2 leads)

```bash
python train_model.py
```

What happens (explain this in the viva):
1. Each row is turned into ~47 features (`features.py`): path relative to its start and scaled by hand size, net displacement,
   path length, straightness, bounding box, **total turning angle** (about +/-360 degrees for a circle, about 0 for a swipe), speed, number of direction reversals.
2. **Split by session**: whole sessions are held out as the test set. Frames and samples from the same sitting look alike, so random
   splitting would give inflated accuracy.
3. **Tuning** by grouped cross-validation on the training sessions (the "validation" step): KNN (k, weights), Random Forest (trees, depth, leaf size), SVM (C, gamma).
4. The final exam: every tuned model predicts the untouched test sessions. Metrics: accuracy, macro precision, recall, F1, confusion matrix, latency.
5. The **best model is selected by cross-validated F1** (not by test score, so the test set stays unbiased). Use `--select-by test` only if your supervisor requires "selected on test results", and say so in the report.
6. Saved: `models/gesture_model.pkl` plus everything in `results/`.

Options: `--test-sessions sara/s1,sara/s2` (hold out a whole person: the strongest test), `--augment` (adds mirrored copies to training data, swapping left/right labels), `--refit-all` (retrain the chosen model on all data before saving, after evaluation is done).

### Outputs to use in the report
| File | Use |
|---|---|
| `results/model_comparison.csv` / `.png` | main comparison table and bar chart |
| `results/confusion_<model>.png` | confusion matrices (which gestures get confused?) |
| `results/classification_report_<model>.txt` | per-class precision / recall / F1 |
| `results/errors_<model>.csv` | the misclassified test samples (error analysis) |
| `results/rf_feature_importance.png` | which features matter (turning angle? net displacement?) |
| `results/summary.json` | split description, selected model |

### How to read results honestly
- Do **not** claim a winner in advance. Report what the experiment shows.
- Typical confusions: `circle` vs `other` (partial arcs), `wave_*` vs `other` (diagonal swipes), `move_up` vs `wave` when strokes are tilted. Show the confusion matrix and explain.
- If the split warning says "random stratified (optimistic)", you do not have enough sessions yet. Record more before reporting.
- With few samples, differences of 1-2 percentage points between models are not meaningful.

**If accuracy is poor:** (1) look at `trajectories.png` for mislabeled samples, (2) record more varied `other` data, (3) check that you perform gestures consistently,
(4) check the segmenter is not cutting gestures (see tuning below), (5) only then try wider hyper-parameter grids.

---

## 6. Step 4: live control (Member 3 leads)

### 6a. Safe dry run (nothing is sent to any program)
```bash
python presentation_controller.py --dry-run
```
Press `SPACE` to arm. Perform gestures and watch the HUD: FPS, segmenter state (IDLE / RECORDING), speed, predicted class probabilities, last decision.
Press `D` to toggle the debug panel. Red dots show the path being recorded.

### 6b. Real PowerPoint
1. Open a deck, start the slideshow (F5), **click on the slideshow so it has keyboard focus**.
2. Run `python presentation_controller.py` (starts **paused**). Put the camera window where it does not cover the slideshow (or use a second monitor).
3. Press `SPACE` in the camera window to arm. (Focus moves to the camera window. Click the slideshow again, or Alt-Tab. Key presses go to whichever window has focus. This is the main gotcha.)
4. Gesture. `N` / `P` in the camera window are manual next/previous fallbacks. Slam the mouse into a screen corner to abort PyAutoGUI (fail-safe).

### Safety features (implement-and-explain list for the viva)
- starts paused; arm/disarm with `SPACE`
- **confidence thresholds** per action (higher for destructive ones: end slideshow needs 0.85) in `config.py`; `--conf-offset 0.1` makes everything stricter
- **`other` class** ignored
- **cooldown** (1.2 s) after every action, which also swallows the return stroke of a swipe
- manual keyboard fallback; dry-run mode; PyAutoGUI fail-safe
- every decision logged to `logs/session_log.csv`

### Changing actions or platform
Edit `GESTURE_ACTIONS` in `config.py`. Examples: macOS PowerPoint start slideshow `["command", "shift", "return"]`;
Google Slides present `["ctrl", "f5"]`; Keynote uses arrow keys for next/previous.

### Tuning the segmenter (the most common real-world fix)
Watch `speed` in the debug line while you move.
| Symptom | Change in `config.py` |
|---|---|
| Resting hand triggers recording | raise `START_SPEED` (2.5 -> 3.0) |
| Normal-speed gestures are not detected | lower `START_SPEED` (2.5 -> 2.0) |
| Gesture "never finishes" / feels laggy | raise `STOP_SPEED` or lower `STOP_HOLD_S` |
| Gesture gets cut in the middle (esp. circle) | lower `STOP_SPEED` or raise `STOP_HOLD_S` |
| Fast return stroke triggers the opposite gesture | raise `COOLDOWN_S`, or return more slowly |
**After changing these, re-collect the dataset** (the model was trained on segments cut with the old values).

---

## 7. Step 5: evaluate the live system (Week 4)

Objective 6 of your proposal (usability and reliability) needs live measurements, not just offline accuracy.

1. **Scripted trial**: arm the app and perform each of the 5 gestures 20 times in a fixed random order. For each trial record: expected gesture, action that actually happened (correct / wrong action / nothing).
   Compute per-gesture success rate and false triggers.
2. **Conditions**: repeat in (a) normal light, (b) dim light, (c) far (2 m), (d) a person who is not in the training data. This is where "unseen people" is tested.
3. **Idle test**: talk and gesture naturally for 2 minutes while armed and count false triggers (target: 0 or close to it).
4. **Latency**: `python evaluate_live_log.py` reports the delay between the end of your movement and the key press. Expect roughly 250-400 ms, dominated by the 0.2 s "hand has stopped" wait (`STOP_HOLD_S`), not by model inference (<30 ms).

Report results as measured, with the number of trials. Do not describe the system as universally reliable.

---

## 8. Updated text for the proposal / report

**Research question:** Which of KNN, Random Forest and SVM performs best at recognising dynamic hand gestures (swipe left/right, circle, up, down) from hand-landmark trajectories, and can the selected model control a presentation reliably in real time?

**Objectives (replace 1-2):**
1. To develop a real-time dynamic hand-gesture recognition system using webcam input and MediaPipe hand tracking.
2. To collect a labeled dataset of hand-motion trajectories for five gestures plus a negative class.
(3-6 unchanged: compare KNN/RF/SVM, evaluate with accuracy/precision/recall/F1/confusion matrices, integrate into a slide controller, evaluate usability and reliability.)

**Limitations (replace the static-gesture points):**
- Only five predefined dynamic gestures (plus `other`); not arbitrary movements or sign language.
- Gestures must be deliberate and reasonably fast; a gesture is detected after the hand briefly stops, giving a response delay of roughly 0.3 s.
- Accuracy varies with lighting, camera quality, distance, frame rate and the person; results on unseen people must be reported separately.
- Accidental movements can still trigger actions despite the `other` class, cooldown and confidence thresholds.
- Key presses go to whichever window has focus; behaviour depends on OS and the slideshow window.
- Not described as universally reliable until tested on unseen people and recording sessions.

---

## 9. Four-week plan (dynamic version)

| Week | Everyone | Member 1 | Member 2 | Member 3 |
|---|---|---|---|---|
| 1 | setup, agree `config.py`, smoke test | collector tuning, protocol, first sessions | reviews features, drafts split plan | dry-run app with a dummy model, HUD |
| 2 | record sessions (each person >= 2) | validate, clean, document dataset | train, compare, error analysis, save model | integrate real model, PowerPoint test |
| 3 | live testing of each other's gestures | extra `other` data from failures | retrain with new data, `--augment` experiment | tune segmenter / thresholds, safety |
| 4 | final experiments, rehearse demo + viva | dataset section, slides | ML section, graphs, tables | live results, demo script, latency |

---

## 10. Viva questions you should be able to answer

1. *Why dynamic gestures need a different approach?* A static pose is one frame; a movement is a sequence. We must decide when it starts/ends and describe its shape.
2. *Why not a CNN/LSTM?* MediaPipe already gives structured coordinates; with ~500 samples, engineered trajectory features + classical ML are appropriate and explainable. An LSTM or 1D-CNN is future work.
3. *How is a gesture segmented?* Speed over the last 0.1 s, in hand sizes per second; starts above `START_SPEED`, ends after `STOP_HOLD_S` below `STOP_SPEED`.
4. *Why normalise by hand size and start position?* So the model is invariant to where you stand and how far you are from the camera.
5. *Why resample to 16 points?* Gestures have different lengths; classifiers need a fixed-size input.
6. *Why the `other` class?* To reject unintended movement; otherwise every movement would be forced into a command.
7. *Why split by session?* Samples from one sitting are near-duplicates; random splits leak information and inflate accuracy.
8. *Why scale features for KNN and SVM but not RF?* Distance-based models are dominated by large-valued features. Trees are scale-invariant (we scale anyway in the pipeline for uniformity).
9. *What does the confusion matrix show?* Which gestures are confused (e.g. circle vs partial arc in `other`).
10. *Why is the return stroke a problem and how is it handled?* The hand returns after a swipe and looks like the opposite swipe. Handled by the speed threshold (slow returns are ignored) and the cooldown.
11. *Why is end-slideshow harder to trigger?* Higher cost of a false positive, so a higher confidence threshold.
12. *What are the limitations?* See section 8.

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `AttributeError ... 'solutions'` | wrong MediaPipe: `pip install mediapipe==0.10.14` on Python 3.9-3.12 |
| Webcam does not open | `--camera 1`; close Zoom/Teams; allow camera permission |
| Nothing is detected | check `hand=yes` in the debug line; improve lighting; show the whole hand |
| Gestures recorded twice (swipe + return) | return the hand slowly, or press `U`; raise `START_SPEED` |
| Right/left are swapped | you are viewing the image un-mirrored. The code mirrors it; do not mirror the video again elsewhere |
| Keys go to the wrong window | click the slideshow after arming; use `--dry-run` to test logic first |
| Model predicts `other` for everything | too many `other` samples or too few gesture samples; check class balance; gesture more deliberately |
| `train_model.py` warns about random split | fewer than 3 sessions; record more sessions |

## Choosing the application (PowerPoint, YouTube, VLC, music, your own)
Easiest: run the menu
```
python launcher.py
```
Pick a number, optionally paste a PPT / video path or a link (it opens for you), then press SPACE in the camera window.

Built-in modes: `ppt`, `gslides` (Google Slides), `youtube`, `video` (Netflix etc.), `vlc`, `music` (Spotify, works without focus), `reader` (PDF / web page).
Same gestures and same model, only the keys change. Direct commands:
```
python presentation_controller.py --list-modes
python presentation_controller.py --mode youtube
python presentation_controller.py --mode ppt --focus      (Windows: brings the window to the front for you)
```
While it is running you can press **1-9** in the camera window to switch mode on the fly.

Your own application (no recording, no training):
```
python add_app.py            # asks: name, what to open, which key for each gesture
python add_app.py --list
python add_app.py --remove NAME
```
It appears in the launcher menu. Gestures you added with `add_gesture.py` work in every mode.

## Hand coming back after a swipe (return guard)
After a swipe the OPPOSITE swipe is ignored for `RETURN_GUARD_S` (1.5 s, config.py). So you can wave right,
bring the hand back FAST, and wave right again without going backwards. The terminal shows
`ignored: 'wave_left' ... looks like the hand COMING BACK`. If you really want to go back a slide right away,
wait 1.5 s (or use `--return-guard 0.8`; `--return-guard 0` switches it off).

## Live direction double-check
Before a swipe is sent, its path is checked once more with the same rule the recorder used: a `wave_left` must really
have gone further LEFT than right. Otherwise the terminal prints `ignored: model said 'wave_left' ... does not match`.
(`--no-shape-check` switches it off.)
