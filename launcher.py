"""
launcher.py  -  pick the application, (optionally) open your file / link, start gesture control.

    python launcher.py

Menu:  choose PowerPoint, YouTube, VLC, music, ... or one of your own apps (add_app.py).
Then paste a PPT / video path or a link if you want it opened for you (Enter = skip),
and the controller starts for that application.
"""
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

import profiles

HERE = Path(__file__).resolve().parent


def open_target(target):
    """Open a link, a file (pptx, mp4, pdf ...) or a program."""
    target = target.strip().strip('"').strip("'")
    if not target:
        return False
    if target.lower().startswith(("http://", "https://")):
        webbrowser.open(target)
        return True
    p = Path(target).expanduser()
    if p.exists():
        if sys.platform == "win32":
            os.startfile(str(p))                                       # noqa: opens with the default app
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)])
        return True
    try:                                                               # a program name such as notepad.exe
        subprocess.Popen(target, shell=True)
        return True
    except OSError as e:
        print(f"   could not open '{target}': {e}")
        return False


def choose(names, all_p):
    print("\nKis application ko gestures se control karna hai?\n")
    for i, n in enumerate(names, 1):
        print(f"  {i}) {all_p[n]['title']}" + ("   [meri apni app]" if all_p[n]["custom"] else ""))
    print("\n  A) Nayi apni application add karo")
    print("  Q) Bahar niklo")
    while True:
        c = input("\nNumber likho: ").strip().lower()
        if c == "q":
            return None
        if c == "a":
            subprocess.call([sys.executable, str(HERE / "add_app.py")])
            return "reload"
        if c.isdigit() and 1 <= int(c) <= len(names):
            return names[int(c) - 1]
        print("   Sahi number likho.")


def main():
    while True:
        all_p = profiles.all_profiles()
        names = list(all_p)
        pick = choose(names, all_p)
        if pick is None:
            return
        if pick != "reload":
            break
    prof = all_p[pick]

    hint = f"Enter = {prof['launch']}" if prof.get("launch") else "Enter = skip"
    target = input(f"\nKoi file ya link kholni hai? (PPT / video ka path ya link paste karo; {hint}): ").strip()
    if not target:
        target = prof.get("launch") or ""
    if target:
        print(f"Opening: {target}")
        open_target(target)

    cmd = [sys.executable, str(HERE / "presentation_controller.py"), "--mode", pick]
    if sys.platform == "win32" and prof.get("focus"):
        cmd.append("--focus")
    if input("\nSirf test (dry-run, keys nahi bhejni)? [y/N]: ").strip().lower() == "y":
        cmd.append("--dry-run")
    print("\nController shuru ho raha hai. Camera window mein SPACE dabao to gestures ON ho jayenge.\n")
    sys.exit(subprocess.call(cmd, cwd=str(HERE)))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
