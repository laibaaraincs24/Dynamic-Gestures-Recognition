"""
train_model.py  -  MEMBER 2 (Machine Learning & Evaluation)

Trains and compares K-Nearest Neighbors, Random Forest and SVM on the dynamic-
gesture dataset, evaluates them on a held-out TEST set, and saves the best one.

Usage
-----
    python train_model.py                      # automatic session-based split
    python train_model.py --test-sessions ayesha/s4,sara/s2
    python train_model.py --augment            # add left-right mirrored copies (training only)
    python train_model.py --refit-all          # final model re-trained on train+test data

Evaluation design (important for the report / viva)
---------------------------------------------------
* Consecutive samples from one sitting look alike, so a random split would give
  inflated accuracy.  We split BY SESSION (user/session): the test sessions are
  never seen during training or tuning.
* Hyper-parameters are tuned with GroupKFold cross-validation INSIDE the training
  sessions (this plays the role of the validation set).
* The best model is selected by cross-validated macro-F1 (not by test score, so the
  test set stays an unbiased final exam).  Use --select-by test to change this.
* Reported: accuracy, macro precision / recall / F1, confusion matrices,
  per-class report, misclassified samples, prediction latency.

Outputs: models/gesture_model.pkl  and  results/*  (csv, json, png, txt)
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config as cfg
import features as F

SEED = 42


def build_models():
    """name -> (pipeline, parameter grid).  Scaling matters for KNN and SVM."""
    return {
        "KNN": (Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier())]),
                {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]}),
        "RandomForest": (Pipeline([("scale", StandardScaler()),
                                   ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))]),
                         {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 10, 20],
                          "clf__min_samples_leaf": [1, 2]}),
        "SVM": (Pipeline([("scale", StandardScaler()),
                          ("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
                {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01, 0.003]}),
    }


def load(path):
    df = pd.read_csv(path)
    missing = [c for c in cfg.CSV_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns {missing}")
    df = df.dropna(subset=cfg.CSV_COLUMNS).reset_index(drop=True)
    df = df[df["label"].isin(cfg.GESTURES)].reset_index(drop=True)
    df["group"] = df["user"].astype(str) + "/" + df["session"].astype(str)
    return df


def split(df, test_sessions, test_size=0.25):
    groups = df["group"].to_numpy()
    y = df["label"].to_numpy()
    uniq = np.unique(groups)
    if test_sessions:
        wanted = set(test_sessions)
        unknown = wanted - set(uniq)
        if unknown:
            raise SystemExit(f"Unknown test sessions {sorted(unknown)}. Available: {list(uniq)}")
        test_mask = np.isin(groups, list(wanted))
        return np.where(~test_mask)[0], np.where(test_mask)[0], "session-based (chosen)"
    if len(uniq) >= 3:
        for seed in range(SEED, SEED + 200):          # find a split where every class is in both sets
            tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(df, y, groups))
            if set(y[tr]) == set(cfg.GESTURES) and set(y[te]) == set(cfg.GESTURES):
                return tr, te, f"session-based (held-out: {sorted(set(groups[te]))})"
        print("WARNING: could not find a session split containing all classes in both sets.")
    print("\n!!! WARNING: fewer than 3 sessions - using a random stratified split.\n"
          "!!! Test accuracy will be OPTIMISTIC.  Record more sessions before reporting results.\n")
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=SEED)
    return tr, te, "RANDOM stratified (optimistic - too few sessions)"


def mirror_augment(raw, y, g):
    """Add left-right mirrored copies: wave_right <-> wave_left, others keep their label."""
    swap = {"wave_right": "wave_left", "wave_left": "wave_right"}
    return (np.vstack([raw, [F.mirror_raw(r) for r in raw]]),
            np.concatenate([y, [swap.get(l, l) for l in y]]),
            np.concatenate([g, g]))


def raw_matrix(df):
    return df[["duration", "hand_size"] + cfg.X_COLUMNS + cfg.Y_COLUMNS].to_numpy(float)


def latency_ms(model, x, reps=200):
    model.predict_proba(x[:1])
    t = time.perf_counter()
    for _ in range(reps):
        model.predict_proba(x[:1])
    return (time.perf_counter() - t) / reps * 1000


def plot_confusion(cm, classes, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axes[0], cbar=False)
    axes[0].set_title(f"{title}: counts")
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=classes, yticklabels=classes,
                ax=axes[1], cbar=False)
    axes[1].set_title(f"{title}: row-normalised (recall)")
    for ax in axes:
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.tick_params(axis="x", rotation=40)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", default=str(cfg.DATASET_CSV))
    ap.add_argument("--test-sessions", default="", help="comma list of user/session ids to hold out")
    ap.add_argument("--select-by", choices=["cv", "test"], default="cv")
    ap.add_argument("--use-model", choices=["KNN", "RandomForest", "SVM"], default=None,
                    help="save this model instead of the automatically selected best one")
    ap.add_argument("--augment", action="store_true", help="mirror augmentation (training data only)")
    ap.add_argument("--refit-all", action="store_true", help="refit the chosen model on train+test before saving")
    args = ap.parse_args()

    cfg.RESULTS_DIR.mkdir(exist_ok=True); cfg.MODEL_DIR.mkdir(exist_ok=True)
    df = load(args.csv)
    print(f"Loaded {len(df)} samples, {df['group'].nunique()} user/session groups")
    print(df["label"].value_counts().to_string(), "\n")

    tr, te, split_desc = split(df, [s for s in args.test_sessions.split(",") if s])
    print("Split:", split_desc, f"-> train {len(tr)}, test {len(te)}")

    raw = raw_matrix(df)
    y = df["label"].to_numpy(); g = df["group"].to_numpy()
    raw_tr, y_tr, g_tr = raw[tr], y[tr], g[tr]
    if args.augment:
        raw_tr, y_tr, g_tr = mirror_augment(raw_tr, y_tr, g_tr)
        print(f"Mirror augmentation on: training set now {len(y_tr)} samples")
    X_tr = np.vstack([F.features_from_raw(r) for r in raw_tr])
    X_te = np.vstack([F.features_from_raw(r) for r in raw[te]])
    y_te = y[te]

    n_groups_tr = len(np.unique(g_tr))
    if n_groups_tr >= 3:
        cv = list(GroupKFold(n_splits=min(5, n_groups_tr)).split(X_tr, y_tr, g_tr))
        print(f"Validation: GroupKFold({min(5, n_groups_tr)}) over training sessions")
    else:
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        print("Validation: StratifiedKFold(5)  (too few training sessions for grouped CV)")

    classes = [c for c in cfg.GESTURES if c in set(y_tr)]
    rows, fitted, reports = [], {}, {}
    for name, (pipe, grid) in build_models().items():
        print(f"\n== {name}: tuning ...")
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        model = gs.best_estimator_
        pred = model.predict(X_te)
        p, r, f1, _ = precision_recall_fscore_support(y_te, pred, labels=classes, average="macro", zero_division=0)
        acc = accuracy_score(y_te, pred)
        lat = latency_ms(model, X_te)
        print(f"   best params: {gs.best_params_}")
        print(f"   CV macro-F1 {gs.best_score_:.3f} | TEST acc {acc:.3f}  P {p:.3f}  R {r:.3f}  F1 {f1:.3f} | {lat:.2f} ms/pred")
        rows.append(dict(model=name, cv_f1_macro=gs.best_score_, test_accuracy=acc, test_precision_macro=p,
                         test_recall_macro=r, test_f1_macro=f1, latency_ms=lat,
                         best_params=json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()})))
        fitted[name] = model
        reports[name] = classification_report(y_te, pred, labels=classes, zero_division=0)
        (cfg.RESULTS_DIR / f"classification_report_{name}.txt").write_text(reports[name])
        plot_confusion(confusion_matrix(y_te, pred, labels=classes), classes, name,
                       cfg.RESULTS_DIR / f"confusion_{name}.png")
        wrong = df.iloc[te][pred != y_te][["label", "user", "session", "duration"]].copy()
        wrong["predicted"] = pred[pred != y_te]
        wrong.to_csv(cfg.RESULTS_DIR / f"errors_{name}.csv", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(cfg.RESULTS_DIR / "model_comparison.csv", index=False)

    # ---- comparison chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    metrics = ["test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "F1 (macro)"]
    w = 0.2
    for i, (m, lab) in enumerate(zip(metrics, labels)):
        ax.bar(np.arange(len(res)) + (i - 1.5) * w, res[m], w, label=lab)
    ax.set_xticks(range(len(res))); ax.set_xticklabels(res["model"])
    ax.set_ylim(0, 1.05); ax.set_ylabel("score on held-out test sessions"); ax.legend(loc="lower right")
    ax.set_title("Model comparison"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(cfg.RESULTS_DIR / "model_comparison.png", dpi=140); plt.close(fig)

    # ---- random-forest feature importance (nice for the viva)
    rf = fitted["RandomForest"].named_steps["clf"]
    imp = pd.Series(rf.feature_importances_, index=F.FEATURE_NAMES).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp[::-1].plot.barh(ax=ax); ax.set_title("Random Forest: top-15 feature importances")
    fig.tight_layout(); fig.savefig(cfg.RESULTS_DIR / "rf_feature_importance.png", dpi=140); plt.close(fig)

    # ---- choose and save
    key = "cv_f1_macro" if args.select_by == "cv" else "test_f1_macro"
    best_row = res.sort_values([key, "latency_ms"], ascending=[False, True]).iloc[0]
    best = best_row["model"]
    if args.use_model:
        best = args.use_model
        best_row = res[res["model"] == best].iloc[0]
        print(f"(--use-model: saving {best} instead of the automatic choice)")
    print(f"\nBest model by {key}: {best}")
    final = fitted[best]
    if args.refit_all:
        X_all = np.vstack([F.features_from_raw(r) for r in raw])
        final.fit(X_all, y)
        print("Refit chosen model on ALL data (test metrics above refer to the train-only fit).")
    bundle = {"model": final, "classes": list(final.classes_), "model_name": best,
              "n_points": cfg.N_POINTS, "feature_names": F.FEATURE_NAMES,
              "split": split_desc, "metrics": best_row.drop("best_params").to_dict(),
              "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    joblib.dump(bundle, cfg.MODEL_PATH)
    (cfg.RESULTS_DIR / "summary.json").write_text(json.dumps(
        {"best_model": best, "selected_by": key, "split": split_desc, "n_train": int(len(tr)),
         "n_test": int(len(te)), "results": json.loads(res.to_json(orient="records"))}, indent=2))
    print(f"Saved {cfg.MODEL_PATH}")
    print("\n", res.drop(columns="best_params").round(3).to_string(index=False))
    print("\nClassification report of the selected model (test sessions):\n", reports[best])


if __name__ == "__main__":
    main()
