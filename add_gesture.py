"""
add_gesture.py  -  add or remove a gesture in config.py WITHOUT editing it by hand.

Examples
--------
    python add_gesture.py --list
    python add_gesture.py zigzag --label "Laser pointer" --keys ctrl+l --conf 0.75
    python add_gesture.py double_swipe --label "Last slide" --keys end
    python add_gesture.py --remove zigzag

What it does: inserts the name into GESTURES (before "other") and the action into
GESTURE_ACTIONS.  A backup is saved as config.py.bak.  After adding, record examples:
    python collect_dataset.py --user YOU --session s1      (press the new number key)
    python validate_dataset.py
    python train_model.py

Key names are PyAutoGUI names: right, left, up, down, home, end, esc, f5, b, ctrl, shift, alt,
space, enter, pageup, pagedown ...  Join combinations with '+': ctrl+l, shift+f5.
"""
import argparse
import py_compile
import re
import shutil
import sys
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.py"
MAX_GESTURES = 9          # the collector selects gestures with number keys 1-9


def list_gestures(text):
    block = re.search(r"GESTURES = \[(.*?)\n\]", text, re.S).group(1)
    return re.findall(r'^\s*"([a-z0-9_]+)"', block, re.M)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("name", nargs="?", help="new gesture name, e.g. zigzag (lowercase, letters/digits/_)")
    ap.add_argument("--label", help="text shown on screen, e.g. 'Laser pointer'")
    ap.add_argument("--keys", help="keys to press, e.g. ctrl+l")
    ap.add_argument("--conf", type=float, default=0.75, help="minimum confidence 0-1 (default 0.75)")
    ap.add_argument("--remove", metavar="NAME", help="remove a gesture")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help=argparse.SUPPRESS)
    a = ap.parse_args()

    path = Path(a.config)
    text = path.read_text()
    names = list_gestures(text)

    if a.list or (not a.name and not a.remove):
        print("Gestures (number key in the collector):")
        for i, n in enumerate(names, 1):
            print(f"  [{i}] {n}")
        return

    new = text
    if a.remove:
        n = a.remove
        if n not in names or n == "other":
            sys.exit(f"'{n}' is not a removable gesture. Current: {names}")
        new = re.sub(rf'^\s*"{n}",[^\n]*\n', "", new, count=1, flags=re.M)
        new = re.sub(rf'^\s*"{n}":\s*\(.*\),[^\n]*\n', "", new, count=1, flags=re.M)
        action = "removed"
    else:
        n = a.name
        if not re.fullmatch(r"[a-z][a-z0-9_]*", n):
            sys.exit("Name must be lowercase letters, digits or underscores, e.g. zigzag")
        if n in names:
            sys.exit(f"'{n}' already exists.")
        if not a.label or not a.keys:
            sys.exit("Please give --label and --keys, e.g.  --label 'Laser pointer' --keys ctrl+l")
        if len(names) + 1 > MAX_GESTURES:
            sys.exit(f"At most {MAX_GESTURES} gestures (number keys 1-9) are supported.")
        if not 0 < a.conf <= 1:
            sys.exit("--conf must be between 0 and 1")
        keys = [k.strip().lower() for k in a.keys.split("+") if k.strip()]
        keys_src = "[" + ", ".join(f'"{k}"' for k in keys) + "]"
        label = a.label.replace('"', "'")
        # 1) name goes just before "other"
        new, c1 = re.subn(r'(\n)(\s*)("other",)', rf'\1\2"{n}",   # added by add_gesture.py\n\2\3', new, count=1)
        # 2) action goes just before the closing brace of GESTURE_ACTIONS
        new, c2 = re.subn(r'(GESTURE_ACTIONS = \{.*?)(\n\})', rf'\1\n    "{n}": ("{label}", {keys_src}, {a.conf}),\2',
                          new, count=1, flags=re.S)
        if not (c1 and c2):
            sys.exit('Could not edit config.py automatically (is "other" still in GESTURES?). Edit it by hand.')
        action = "added"

    shutil.copy(path, str(path) + ".bak")
    path.write_text(new)
    try:
        py_compile.compile(str(path), doraise=True)
    except py_compile.PyCompileError as exc:
        shutil.copy(str(path) + ".bak", path)
        sys.exit(f"Edit produced invalid Python, restored the original.\n{exc}")

    names = list_gestures(new)
    print(f"{action} '{n}'.  Gestures now:")
    for i, g in enumerate(names, 1):
        print(f"  [{i}] {g}")
    if action == "added":
        print(f"\nNext: python collect_dataset.py --user YOURNAME --session s1   (press {names.index(n) + 1}, "
              "perform it ~80 times)\nthen: python validate_dataset.py ; python train_model.py")
    else:
        print("\nOld samples with this label are ignored by training; re-run train_model.py.")


if __name__ == "__main__":
    main()
