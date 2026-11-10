"""
evaluate_live_log.py  -  MEMBER 3 (Real-Time Application & Integration)

Summarises logs/session_log.csv written by presentation_controller.py:
how many gestures were sent / ignored, average confidence, and the delay between
the END of your hand movement and the key press (this is the "response time").

Usage:  python evaluate_live_log.py [--log logs/session_log.csv]

For a true success rate you also need ground truth: perform a scripted list of
gestures (e.g. 20 x each) and tick hit / miss / wrong-action in a table (see GUIDE.md).
"""
import argparse

import pandas as pd

import config as cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(cfg.LOG_DIR / "session_log.csv"))
    args = ap.parse_args()
    df = pd.read_csv(args.log)
    print(f"{len(df)} recognised gesture events\n")
    print("Outcome counts:\n", df["outcome"].value_counts().to_string(), "\n")
    sent = df[df["outcome"] == "sent"]
    if len(sent):
        g = sent.groupby("gesture").agg(
            sent=("gesture", "size"),
            mean_conf=("confidence", "mean"),
            median_delay_ms=("end_to_action_ms", "median"),
            mean_inference_ms=("inference_ms", "mean"),
        ).round(2)
        print("Actions sent per gesture:\n", g.to_string(), "\n")
        print(f"Overall median delay from end of movement to key press: "
              f"{sent['end_to_action_ms'].median():.0f} ms")
    rej = df[df["outcome"].isin(["ignored_low_conf", "ignored_other"])]
    print(f"Rejected (low confidence / 'other'): {len(rej)} of {len(df)} "
          f"({100 * len(rej) / max(len(df), 1):.0f}%)")


if __name__ == "__main__":
    main()
