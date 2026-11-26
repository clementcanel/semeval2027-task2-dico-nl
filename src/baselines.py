"""Non-neural baselines, scored with the official scorer on the validation split and on dev.

  majority      most frequent train label
  random        uniform over the four labels (seed 0)
  length_rule   more words in text1 -> FORWARD, more in text2 -> BACKWARD, tie -> EQUIVALENCE
  features_lr   logistic regression on length and word-overlap features (independent + joint decoding)
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import LABELS, RUNS, load_splits, print_summary, score_all


def length_rule(df):
    out = []
    for a, b in zip(df["text1"], df["text2"]):
        na, nb = len(a.split()), len(b.split())
        out.append("FORWARD_ENTAILMENT" if na > nb else "BACKWARD_ENTAILMENT" if na < nb else "EQUIVALENCE")
    return out


def features(df) -> np.ndarray:
    rows = []
    for a, b in zip(df["text1"], df["text2"]):
        a, b = a.lower(), b.lower()
        wa, wb = set(a.split()), set(b.split())
        inter = len(wa & wb)
        rows.append([
            len(a.split()), len(b.split()), len(a.split()) - len(b.split()), len(a) - len(b),
            inter, len(wa - wb), len(wb - wa), inter / max(1, len(wa | wb)),
            float(a in b), float(b in a), float(a == b),
        ])
    return np.array(rows, dtype=float)


def main() -> None:
    train, val, dev = load_splits()
    splits = {"val": val, "dev": dev}

    majority = train["label"].value_counts().sort_index().idxmax()
    rng = np.random.default_rng(0)
    preds = {
        "majority": {s: [majority] * len(d) for s, d in splits.items()},
        "random": {s: list(rng.choice(LABELS, size=len(d))) for s, d in splits.items()},
        "length_rule": {s: length_rule(d) for s, d in splits.items()},
    }
    for name, by_split in preds.items():
        run_dir = RUNS / f"baseline_{name}"
        run_dir.mkdir(parents=True, exist_ok=True)
        print_summary(name, score_all(run_dir, splits, preds_by_split=by_split))

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(features(train), train["label"])
    order = [list(clf.classes_).index(l) for l in LABELS]
    probs = {s: clf.predict_proba(features(d))[:, order] for s, d in splits.items()}
    run_dir = RUNS / "baseline_features_lr"
    run_dir.mkdir(parents=True, exist_ok=True)
    print_summary("features_lr", score_all(run_dir, splits, probs_by_split=probs))


if __name__ == "__main__":
    main()
