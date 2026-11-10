"""
profiles.py  -  "which application am I controlling?"

A PROFILE = the same 5 gestures, but different keys for one application.
The trained model never changes; only the key that is pressed changes.

Ready-made profiles (PRESETS below): ppt, gslides, youtube, video, vlc, music, reader.
Your own applications live in  my_apps.json  (made by add_app.py, or edit by hand):

    {"mygame": {"title": "My app", "launch": "notepad.exe", "focus": "Notepad",
                "actions": {"wave_right": ["Next", ["right"], 0.55], "circle": null}}}

* "launch"  (optional) what the launcher opens: a link, a file or a program
* "focus"   (optional, Windows) part of the window title that must be brought to the front
* "actions" gesture -> [description, keys, min confidence];  null = that gesture does nothing here
"""
import json
import sys

import config as cfg

CUSTOM_FILE = cfg.ROOT / "my_apps.json"

# Actions of config.GESTURE_ACTIONS at start-up (includes gestures you added with add_gesture.py).
_BASE = dict(cfg.GESTURE_ACTIONS)

PRESETS = {
    "ppt": {
        "title": "PowerPoint slides",
        "focus": "PowerPoint",
        "actions": {},                                   # = config.GESTURE_ACTIONS (the original mapping)
    },
    "gslides": {
        "title": "Google Slides (browser)",
        "launch": "https://docs.google.com/presentation/",
        "focus": "Google Slides",
        "actions": {
            "wave_right": ("Next slide",         ["right"],          0.55),
            "wave_left":  ("Previous slide",     ["left"],           0.55),
            "circle":     ("Black screen",       ["b"],              0.55),
            "move_up":    ("Start presenting",   ["ctrl", "f5"],     0.60),
            "move_down":  ("Stop presenting",    ["esc"],            0.70),
        },
    },
    "youtube": {
        "title": "YouTube (browser)",
        "launch": "https://www.youtube.com",
        "focus": "YouTube",
        "actions": {
            "wave_right": ("Forward 10 sec",     ["l"],              0.55),
            "wave_left":  ("Back 10 sec",        ["j"],              0.55),
            "circle":     ("Pause / resume",     ["k"],              0.55),
            "move_up":    ("Volume up",          ["up"],             0.60),
            "move_down":  ("Volume down",        ["down"],           0.70),
        },
    },
    "video": {
        "title": "Any video (Netflix, Hotstar, Windows player...)",
        "actions": {
            "wave_right": ("Forward",            ["right"],          0.55),
            "wave_left":  ("Back",               ["left"],           0.55),
            "circle":     ("Pause / resume",     ["space"],          0.55),
            "move_up":    ("Volume up",          ["up"],             0.60),
            "move_down":  ("Volume down",        ["down"],           0.70),
        },
    },
    "vlc": {
        "title": "VLC media player",
        "focus": "VLC",
        "actions": {
            "wave_right": ("Jump forward",       ["right"],          0.55),
            "wave_left":  ("Jump back",          ["left"],           0.55),
            "circle":     ("Pause / resume",     ["space"],          0.55),
            "move_up":    ("Volume up",          ["up"],             0.60),
            "move_down":  ("Volume down",        ["down"],           0.70),
        },
    },
    "music": {
        "title": "Music (Spotify, any player; works without focus)",
        "actions": {
            "wave_right": ("Next track",         ["nexttrack"],      0.55),
            "wave_left":  ("Previous track",     ["prevtrack"],      0.55),
            "circle":     ("Play / pause",       ["playpause"],      0.55),
            "move_up":    ("Volume up",          ["volumeup"],       0.60),
            "move_down":  ("Volume down",        ["volumedown"],     0.70),
        },
    },
    "reader": {
        "title": "PDF / web page / Word reading",
        "actions": {
            "wave_right": ("Page down",          ["pagedown"],       0.55),
            "wave_left":  ("Page up",            ["pageup"],         0.55),
            "circle":     ("Full screen on/off", ["f11"],            0.55),
            "move_up":    ("Go to the top",      ["home"],           0.60),
            "move_down":  ("Go to the bottom",   ["end"],            0.70),
        },
    },
}

# ------------------------------------------------------------------ keys
_NAMED = {"space", "enter", "esc", "tab", "backspace", "delete", "insert", "home", "end", "pageup", "pagedown",
          "up", "down", "left", "right", "shift", "ctrl", "alt", "win", "capslock",
          "playpause", "nexttrack", "prevtrack", "volumeup", "volumedown", "volumemute", "plus", "minus"}
_NAMED |= {f"f{i}" for i in range(1, 13)}
_ALIAS = {"plus": "+", "minus": "-", "escape": "esc", "return": "enter", "control": "ctrl", "pgdn": "pagedown",
          "pgup": "pageup", "windows": "win"}


def parse_keys(text):
    """'ctrl+l' -> ['ctrl', 'l'];  raises ValueError on an unknown key name."""
    keys = []
    for part in str(text).lower().replace(" ", "").split("+"):
        part = _ALIAS.get(part, part)
        if part in ("+", "-") or part in _NAMED or (len(part) == 1 and part.isalnum()):
            keys.append(part)
        else:
            raise ValueError(f"unknown key '{part}'  (examples: right, space, esc, f5, ctrl+l, playpause)")
    if not keys:
        raise ValueError("no key given")
    return keys


# -------------------------------------------------------------- loading
def _clean_actions(name, actions):
    out = {}
    for g, v in (actions or {}).items():
        if g not in cfg.GESTURES or g == cfg.NEGATIVE_CLASS:
            print(f"(my_apps.json) '{name}': unknown gesture '{g}' ignored", file=sys.stderr)
            continue
        if v is None:
            out[g] = None
            continue
        desc, keys, conf = v
        if isinstance(keys, str):
            keys = parse_keys(keys)
        out[g] = (str(desc), list(keys), float(conf))
    return out


def load_custom(path=None):
    path = path or CUSTOM_FILE
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"(!) could not read {path.name}: {e}", file=sys.stderr)
        return {}
    out = {}
    for name, p in raw.items():
        try:
            out[name] = {"title": p.get("title", name), "launch": p.get("launch"), "focus": p.get("focus"),
                         "actions": _clean_actions(name, p.get("actions")), "custom": True}
        except Exception as e:                           # a broken entry must not stop the program
            print(f"(!) {path.name}: profile '{name}' skipped ({e})", file=sys.stderr)
    return out


def all_profiles(custom_path=None):
    """{name: profile}.  Presets first (fixed order), then your own apps."""
    profiles = {n: {"title": p["title"], "launch": p.get("launch"), "focus": p.get("focus"),
                    "actions": dict(p["actions"]), "custom": False} for n, p in PRESETS.items()}
    profiles.update(load_custom(custom_path))
    return profiles


def actions_for(name, profiles=None):
    """The full gesture -> action table for one profile."""
    profiles = profiles or all_profiles()
    if name not in profiles:
        raise KeyError(f"unknown mode '{name}'. Available: {', '.join(profiles)}")
    merged = {**_BASE, **profiles[name]["actions"]}
    return {g: a for g, a in merged.items() if a is not None}


def save_custom(name, profile, path=None):
    path = path or CUSTOM_FILE
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data[name] = profile
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    for n, p in all_profiles().items():
        print(f"{n:<9} {p['title']}" + ("   [yours]" if p["custom"] else ""))
