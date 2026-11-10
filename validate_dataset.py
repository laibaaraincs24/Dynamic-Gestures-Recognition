"""
validate_dataset.py  -  MEMBER 1 (Dataset & Computer Vision)

Checks data/dataset.csv for problems and writes:
    results/dataset_report.md      class / user / session counts + warnings
    results/trajectories.png       overlay of all paths per gesture (blue = ok, RED = flagged as wrong)

Usage:  python validate_dataset.py [--csv data/dataset.csv] [--clean]
--clean  writes data/dataset_clean.csv without the invalid rows.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg
import features as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(cfg.DATASET_CSV))
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    cfg.RESULTS_DIR.mkdir(exist_ok=True)
    warnings, bad = [], pd.Series(False, index=df.index)

    missing_cols = [c for c in cfg.CSV_COLUMNS if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Missing columns: {missing_cols}")

    # 1. missing / non-finite values
    num = df[cfg.CSV_COLUMNS[3:]].apply(pd.to_numeric, errors="coerce")
    nan_rows = ~np.isfinite(num.to_numpy()).all(axis=1)
    if nan_rows.any():
        warnings.append(f"{nan_rows.sum()} rows contain missing / non-numeric values")
        bad |= nan_rows
    # 2. unknown labels
    unknown = ~df["label"].isin(cfg.GESTURES)
    if unknown.any():
        warnings.append(f"{unknown.sum()} rows have unknown labels: {sorted(df.loc[unknown, 'label'].unique())}")
        bad |= unknown
    # 3. implausible duration / hand size
    dur_bad = (num["duration"] < cfg.MIN_DURATION_S * 0.9) | (num["duration"] > cfg.MAX_DURATION_S * 1.2)
    if dur_bad.any():
        warnings.append(f"{dur_bad.sum()} rows have implausible duration")
        bad |= dur_bad
    hs = num["hand_size"]
    hs_bad = (hs < 0.02) | (hs > 0.8)
    if hs_bad.any():
        warnings.append(f"{hs_bad.sum()} rows have implausible hand size (hand too far / too close?)")
        bad |= hs_bad
    # 4. duplicates
    dup = df.duplicated(subset=cfg.X_COLUMNS + cfg.Y_COLUMNS, keep="first")
    if dup.any():
        warnings.append(f"{dup.sum()} duplicate rows")
        bad |= dup
    # 4b. direction / shape check: a "wave_right" sample must really move right, etc.
    #     (catches the fast RETURN stroke that was recorded by mistake)
    raw_cols = ["duration", "hand_size"] + cfg.X_COLUMNS + cfg.Y_COLUMNS
    raw_all = num[raw_cols].to_numpy(float)
    wrong_dir = pd.Series(False, index=df.index)
    reasons = {}
    for i, (label, raw) in enumerate(zip(df["label"], raw_all)):
        if not np.isfinite(raw).all():
            continue
        ok, why = F.check_direction_raw(label, raw)
        if not ok:
            wrong_dir.iloc[i] = True
            reasons[(label, why)] = reasons.get((label, why), 0) + 1
    if wrong_dir.any():
        per = df.loc[wrong_dir, "label"].value_counts().to_dict()
        warnings.append(f"{int(wrong_dir.sum())} of {len(df)} rows have the WRONG DIRECTION / SHAPE for their label {per}")
        for (label, why), c in sorted(reasons.items(), key=lambda kv: -kv[1]):
            warnings.append(f"  - {c} x {label}: {why}")
        warnings.append("Run with --clean to remove them (writes data/dataset_clean.csv), then train on that file")
        bad |= wrong_dir
    # 5. balance and diversity
    counts = df["label"].value_counts().reindex(cfg.GESTURES).fillna(0).astype(int)
    if counts.min() < 40:
        warnings.append(f"smallest class has only {counts.min()} samples (aim for >= 60-80)")
    if counts.max() > 2 * max(counts.min(), 1):
        warnings.append("classes are imbalanced (largest > 2x smallest)")
    groups = df.groupby(["user", "session"]).ngroups
    if groups < 3:
        warnings.append(f"only {groups} user/session group(s); need >= 3 (ideally 4-6, 2+ people) "
                        "so train_model.py can hold out whole sessions for testing")
    if df["user"].nunique() < 2:
        warnings.append("only one person recorded; generalisation to other people is untested")

    # ---- report
    lines = ["# Dataset validation report", "",
             f"- file: `{args.csv}`", f"- samples: **{len(df)}**",
             f"- users: {df['user'].nunique()}, sessions (user+session): {groups}",
             f"- rows flagged invalid: **{int(bad.sum())}**", "",
             "## Samples per class", "", "| gesture | count |", "|---|---|"]
    lines += [f"| {g} | {counts[g]} |" for g in cfg.GESTURES]
    lines += ["", "## Samples per user / session", "", "| user | session | count |", "|---|---|---|"]
    for (u, s), n in df.groupby(["user", "session"]).size().items():
        lines.append(f"| {u} | {s} | {n} |")
    hs_arr = np.maximum(raw_all[:, 1], 1e-4)
    dx_arr = (raw_all[:, 2 + cfg.N_POINTS - 1] - raw_all[:, 2]) / hs_arr                  # net movement right (+)
    dy_arr = -(raw_all[:, 2 + 2 * cfg.N_POINTS - 1] - raw_all[:, 2 + cfg.N_POINTS]) / hs_arr   # net movement up (+)
    summ = pd.DataFrame({"user": df["user"].to_numpy(), "label": df["label"].to_numpy(),
                         "dx": dx_arr, "dy": dy_arr, "flagged": bad.to_numpy()})
    lines += ["", "## Per person: flagged samples and average direction", "",
              "Expected signs: wave_right +, wave_left -, move_up +, move_down -  (units: hand sizes).",
              "A person whose signs are REVERSED probably thought of left/right (or up/down) the other way round.", "",
              "| user | flagged / total | wave_right dx | wave_left dx | move_up dy | move_down dy |",
              "|---|---|---|---|---|---|"]
    def _m(g, label, col):
        v = g.loc[g["label"] == label, col]
        return f"{v.mean():+.1f}" if len(v) else "-"
    for u, g in summ.groupby("user"):
        lines.append(f"| {u} | {int(g['flagged'].sum())} / {len(g)} | {_m(g, 'wave_right', 'dx')} | "
                     f"{_m(g, 'wave_left', 'dx')} | {_m(g, 'move_up', 'dy')} | {_m(g, 'move_down', 'dy')} |")
    lines += ["", "## Summary statistics", "", "```\n" + num[["duration", "hand_size"]].describe().round(3).to_string() + "\n```", "",
              "## Warnings", ""]
    lines += [f"- {w}" for w in warnings] or ["- none"]
    (cfg.RESULTS_DIR / "dataset_report.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # ---- trajectory overlay plot
    fig, axes = plt.subplots(1, len(cfg.GESTURES), figsize=(3.2 * len(cfg.GESTURES), 3.4), sharex=True, sharey=True)
    for ax, g in zip(axes, cfg.GESTURES):
        sub = df[df["label"] == g]
        for idx, r in sub.iterrows():
            xs = r[cfg.X_COLUMNS].to_numpy(float); ys = r[cfg.Y_COLUMNS].to_numpy(float)
            hsz = float(r["hand_size"])
            ax.plot((xs - xs[0]) / hsz, -(ys - ys[0]) / hsz, alpha=0.5 if bad[idx] else 0.25,
                    lw=1.5 if bad[idx] else 1, color="tab:red" if bad[idx] else "tab:blue")
            ax.plot((xs[0] - xs[0]) / hsz, 0, "go", ms=3, alpha=0.4)
        ax.set_title(f"{g} (n={len(sub)}, bad={int(bad[sub.index].sum())})", fontsize=9)
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("up  (hand sizes)")
    for ax in axes:
        ax.set_xlabel("right (hand sizes)")
    fig.tight_layout()
    fig.savefig(cfg.RESULTS_DIR / "trajectories.png", dpi=130)
    print("\nSaved results/dataset_report.md and results/trajectories.png")

    if args.clean:
        out = cfg.DATA_DIR / "dataset_clean.csv"
        df[~bad].to_csv(out, index=False)
        print(f"Wrote {out} ({int((~bad).sum())} rows)")


if __name__ == "__main__":
    main()
