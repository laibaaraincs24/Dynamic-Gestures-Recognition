# Dataset validation report

- file: `C:\Users\PMLS\Desktop\gesture_slides_dynamic\data\dataset.csv`
- samples: **540**
- users: 1, sessions (user+session): 1
- rows flagged invalid: **0**

## Samples per class

| gesture | count |
|---|---|
| wave_right | 93 |
| wave_left | 107 |
| circle | 84 |
| move_up | 90 |
| move_down | 82 |
| other | 84 |

## Samples per user / session

| user | session | count |
|---|---|---|
| laiba | s1 | 540 |

## Per person: flagged samples and average direction

Expected signs: wave_right +, wave_left -, move_up +, move_down -  (units: hand sizes).
A person whose signs are REVERSED probably thought of left/right (or up/down) the other way round.

| user | flagged / total | wave_right dx | wave_left dx | move_up dy | move_down dy |
|---|---|---|---|---|---|
| laiba | 0 / 540 | +2.4 | -2.3 | +2.3 | -3.1 |

## Summary statistics

```
       duration  hand_size
count   540.000    540.000
mean      1.009      0.161
std       0.495      0.052
min       0.275      0.071
25%       0.623      0.122
50%       0.865      0.155
75%       1.413      0.193
max       2.098      0.424
```

## Warnings

- only 1 user/session group(s); need >= 3 (ideally 4-6, 2+ people) so train_model.py can hold out whole sessions for testing
- only one person recorded; generalisation to other people is untested