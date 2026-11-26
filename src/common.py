"""Shared paths, data loading, metrics, joint decoding and scorer wrapper for DiCo-NLI Track 1."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASK_REPO = Path(os.environ.get("DICO_TASK_REPO", ROOT / "external" / "SemEval-2027-Task-2-DiCo-NLI"))
DATA = TASK_REPO / "final_data"
RUNS = Path(os.environ.get("DICO_RUNS", ROOT / "runs"))
RESULTS = ROOT / "results"
WORK = ROOT / "work"  
VAL_IDS = ROOT / "splits" / "val_ids.txt"

TRACK = "track1"
LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

REV = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER": "NEGATIVE_OTHER",
}
SPLIT_SEED = 13
VAL_FRACTION = 0.10


# ---------------------------------------------------------------- data
def data_file(split: str, kind: str = "participant_labeled") -> Path:
    path = DATA / split / f"dico_nli_{split}_{TRACK}_{kind}.csv"
    if not path.exists():
        sys.exit(f"Missing {path}. Run `bash setup_data.sh` first (or set DICO_TASK_REPO).")
    return path


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, dev). val is carved from the official train file; dev is the official dev file."""
    if not VAL_IDS.exists():
        sys.exit(f"Missing {VAL_IDS}. Run `python src/make_split.py` first.")
    full = read_csv(data_file("train"))
    val_ids = set(VAL_IDS.read_text().split())
    is_val = full["instance_id"].isin(val_ids)
    train = full[~is_val].reset_index(drop=True)
    val = full[is_val].reset_index(drop=True)
    dev = read_csv(data_file("dev"))
    return train, val, dev


def gold_path(split: str) -> Path:
    """Reference file (with reverse_pair_id) for the official scorer."""
    if split == "dev":
        return data_file("dev", "reference")
    if split == "val":
        out = WORK / "val_reference.csv"
        if not out.exists():
            ref = read_csv(data_file("train", "reference"))
            ids = set(VAL_IDS.read_text().split())
            sub = ref[ref["instance_id"].isin(ids)]
            rev = set(sub["reverse_pair_id"]) - {""}
            assert rev <= ids, "validation split breaks a reversible pair"
            WORK.mkdir(parents=True, exist_ok=True)
            sub.to_csv(out, index=False)
        return out
    raise ValueError(split)


def load_reference(split: str) -> pd.DataFrame:
    return read_csv(gold_path(split))


def write_predictions(ids, labels, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"instance_id": list(ids), "label": list(labels)}).to_csv(path, index=False)


def write_probs(df: pd.DataFrame, probs: np.ndarray, path: Path) -> None:
    out = pd.DataFrame(probs, columns=[f"p_{l}" for l in LABELS])
    out.insert(0, "instance_id", df["instance_id"].values)
    out.to_csv(path, index=False, float_format="%.6f")


def read_probs(path: Path) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(path, dtype={"instance_id": str})
    return df["instance_id"].tolist(), df[[f"p_{l}" for l in LABELS]].to_numpy()


def argmax_labels(probs: np.ndarray) -> list[str]:
    return [LABELS[i] for i in probs.argmax(1)]


def joint_decode(df: pd.DataFrame, probs: np.ndarray) -> list[str]:
    """Pick one label pair (l, REV[l]) per pair_id that maximises log p_a(l) + log p_b(REV[l]).
    """
    preds = argmax_labels(probs)
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    for _, idx in df.groupby("pair_id", sort=False).indices.items():
        if len(idx) != 2:
            continue
        a, b = idx
        best = max(LABELS, key=lambda l: logp[a, LABEL2ID[l]] + logp[b, LABEL2ID[REV[l]]])
        preds[a], preds[b] = best, REV[best]
    return preds


def weighted_f1(gold: list[str], pred: list[str]) -> float:
    gold, pred = np.asarray(gold), np.asarray(pred)
    total = 0.0
    for l in LABELS:
        tp = np.sum((gold == l) & (pred == l))
        fp = np.sum((gold != l) & (pred == l))
        fn = np.sum((gold == l) & (pred != l))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        total += f * np.sum(gold == l)
    return float(total / len(gold))


def reversible_pairs(ref: pd.DataFrame) -> list[tuple[str, str]]:
    seen, pairs = set(), []
    for iid, rid in zip(ref["instance_id"], ref["reverse_pair_id"]):
        if rid and frozenset((iid, rid)) not in seen:
            seen.add(frozenset((iid, rid)))
            pairs.append((iid, rid))
    return pairs


def consistency(pairs, gold: dict, pred: dict) -> tuple[float, float]:
    soft = hard = 0
    for a, b in pairs:
        soft += pred[a] != "NEGATIVE_OTHER" and pred[b] == REV[pred[a]]
        hard += pred[a] == gold[a] and pred[b] == gold[b]
    return soft / len(pairs), hard / len(pairs)


def local_scores(ref: pd.DataFrame, ids, pred_labels) -> dict:
    pred = dict(zip(ids, pred_labels))
    gold = dict(zip(ref["instance_id"], ref["label"]))
    order = list(ref["instance_id"])
    soft, hard = consistency(reversible_pairs(ref), gold, pred)
    return {
        "weighted_f1": weighted_f1([gold[i] for i in order], [pred[i] for i in order]),
        "soft_cons": soft,
        "hard_cons": hard,
    }

def official_score(split: str, pred_csv: Path, out_dir: Path) -> dict:
    """Run the task's own scorer (cloned repo, not vendored) and return its scores.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "evaluation_functions",
           "--gold", str(gold_path(split).resolve()),
           "--predictions", str(Path(pred_csv).resolve()),
           "--output-dir", str(out_dir.resolve())]
    res = subprocess.run(cmd, cwd=TASK_REPO, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"scorer failed:\n{res.stderr}")
    report = json.loads((out_dir / "scores.json").read_text())
    return {k: report[k] for k in ("weighted_f1", "soft_cons", "hard_cons")}


def score_all(run_dir: Path, split_dfs: dict, probs_by_split: dict | None = None,
              preds_by_split: dict | None = None) -> dict:
    summary = {}
    for split, df in split_dfs.items():
        variants = {}
        if probs_by_split is not None:
            probs = probs_by_split[split]
            write_probs(df, probs, run_dir / f"{split}_probs.csv")
            variants["indep"] = argmax_labels(probs)
            variants["joint"] = joint_decode(df, probs)
        else:
            variants["indep"] = preds_by_split[split]
        for name, labels in variants.items():
            pred_csv = run_dir / f"{split}_pred_{name}.csv"
            write_predictions(df["instance_id"], labels, pred_csv)
            summary[f"{split}_{name}"] = official_score(split, pred_csv, run_dir / "scores" / f"{split}_{name}")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def print_summary(name: str, summary: dict) -> None:
    for key, s in summary.items():
        print(f"{name:40s} {key:12s} F1={s['weighted_f1']:.3f} Soft={s['soft_cons']:.3f} Hard={s['hard_cons']:.3f}")
