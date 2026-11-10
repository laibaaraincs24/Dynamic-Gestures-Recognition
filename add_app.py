"""
add_app.py  -  add your OWN application (a new "mode") by answering a few questions.

    python add_app.py            # asks questions, saves into my_apps.json
    python add_app.py --remove NAME
    python add_app.py --list

For every gesture you say which key to press in that application.  Enter = this gesture does nothing there.
Key names: right, left, up, down, space, enter, esc, home, end, pageup, pagedown, f5, f11, ctrl+s, shift+f5,
playpause, nexttrack, prevtrack, volumeup, volumedown ...   (combinations with '+')
No new recording or training is needed: the same gestures just press different keys.
"""
import argparse
import json
import re
import sys

import config as cfg
import profiles


def ask(prompt, default=""):
    v = input(prompt).strip()
    return v or default


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--remove", metavar="NAME")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for n, p in profiles.load_custom().items():
            print(f"{n:<12} {p['title']}")
        return
    if a.remove:
        path = profiles.CUSTOM_FILE
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if data.pop(a.remove, None) is None:
            raise SystemExit(f"'{a.remove}' not found in my_apps.json")
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"removed '{a.remove}'")
        return

    print(__doc__)
    name = ask("Short name (small letters, e.g. netflix, word, photos): ").lower()
    if not re.fullmatch(r"[a-z0-9_]{2,20}", name):
        raise SystemExit("Name must be 2-20 letters / digits / _")
    if name in profiles.PRESETS:
        raise SystemExit(f"'{name}' is already a built-in mode. Choose another name.")
    title = ask("Menu title (e.g. Netflix in Chrome): ", name)
    launch = ask("What should the launcher open? (link / file / program; Enter = nothing): ") or None
    focus = ask("Window title contains (Windows, so keys reach it; e.g. Netflix; Enter = none): ") or None

    actions = {}
    for g in cfg.GESTURES:
        if g == cfg.NEGATIVE_CLASS:
            continue
        while True:
            txt = input(f"\n  Gesture '{g}'  - key to press (Enter = nothing): ").strip()
            if not txt:
                actions[g] = None
                break
            try:
                keys = profiles.parse_keys(txt)
            except ValueError as e:
                print("   ", e)
                continue
            desc = ask("     what does it do? (short text for the screen): ", "+".join(keys))
            actions[g] = [desc, keys, 0.6]
            break

    profiles.save_custom(name, {"title": title, "launch": launch, "focus": focus, "actions": actions})
    print(f"\nSaved '{name}' in my_apps.json.  Start it with:\n"
          f"    python launcher.py            (it is now in the menu)\n"
          f"    python presentation_controller.py --mode {name}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit(0)
