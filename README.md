# Dynamic Gesture-Controlled Presentation System

Wave your hand to control PowerPoint. Webcam -> MediaPipe hand tracking -> motion segmentation ->
trajectory features -> KNN / Random Forest / SVM -> slide commands.

| Gesture | Action (default) |
|---|---|
| wave right | next slide | 
| wave left | previous slide |
| circle in the air | pause / resume (black screen) |
| move hand up | start / resume slideshow |
| move hand down | stop (exit slideshow) |

**Read `GUIDE.md`**: it has the complete step-by-step walkthrough (setup, data collection, training, live use, evaluation, report and viva help).

## Quick start (Python 3.9 - 3.12)
```bash
pip install -r requirements.txt
python -m unittest discover -s tests          # sanity check (no webcam needed)

python collect_dataset.py --user YOURNAME --session s1     # Member 1: record data (repeat for more sessions/people)
python validate_dataset.py                                  # Member 1: check data
python train_model.py                                       # Member 2: train + compare + save best model
python launcher.py                                          # pick PowerPoint / YouTube / VLC / music / your own app
python presentation_controller.py --dry-run                 # Member 3: test live, sends nothing
python presentation_controller.py                           # Member 3: real PowerPoint control
```

Add your own gestures with `python add_gesture.py NAME --label "..." --keys ctrl+l` (see GUIDE.md, section 2b).

`synthetic_data.py` creates fake data to test the pipeline without a webcam. **Never use it for results.**
