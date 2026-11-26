"""Error analysis for one run: confusion matrix, length-cue breakdown, bootstrap CIs, error dump.
Bootstrap resamples pair_id groups (both directions of a pair move together), 1000 times.
With --compare, reports a paired bootstrap of the score difference (run minus other run).
Writes to results/analysis/<run>_<decoding>/.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import LABELS, RESULTS, RUNS, consistency, load_reference, read_csv, weighted_f1

SHORT = {"EQUIVALENCE": "EQ", "FORWARD_ENTAILMENT": "FWD", "BACKWARD_ENTAILMENT": "BWD", "NEGATIVE_OTHER": "NEG"}


def load_preds(run: str, split: str, decoding: str) -> dict:
    path = RUNS / run / f"{split}_pred_{decoding}.csv"
    if not path.exists():  
        path = RUNS / run / f"{split}_pred_indep.csv"
    df = read_csv(path)
    return dict(zip(df.instance_id, df.label))


def bootstrap(ref: pd.DataFrame, preds: list[dict], n: int = 1000, seed: int = 0) -> np.ndarray:
    """Return an (n, len(preds), 2) array of [weighted F1, HardCons] per resample and system."""
    rng = np.random.default_rng(seed)
    groups = list(ref.groupby("pair_id").indices.values())
    ids = ref.instance_id.to_numpy()
    gold_all = dict(zip(ref.instance_id, ref.label))
    rev = dict(zip(ref.instance_id, ref.reverse_pair_id))
    out = np.zeros((n, len(preds), 2))
    for b in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[i] for i in pick])
        sample = ids[rows]
        gold = [gold_all[i] for i in sample]
        pairs = [(ids[groups[i][0]], rev[ids[groups[i][0]]]) for i in pick if rev[ids[groups[i][0]]]]
        for s, pred in enumerate(preds):
            out[b, s, 0] = weighted_f1(gold, [pred[i] for i in sample])
            out[b, s, 1] = consistency(pairs, gold_all, pred)[1]
    return out


def ci(x: np.ndarray) -> str:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"[{lo:.3f}, {hi:.3f}]"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--decoding", choices=["indep", "joint"], default="indep")
    p.add_argument("--split", choices=["val", "dev"], default="dev")
    p.add_argument("--compare", default="", help="second run for a paired bootstrap")
    p.add_argument("--compare_decoding", choices=["indep", "joint"], default="",
                   help="decoding for --compare (default: same as --decoding)")
    p.add_argument("--n_boot", type=int, default=1000)
    args = p.parse_args()

    out_dir = RESULTS / "analysis" / f"{args.run}_{args.decoding}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = load_reference(args.split)
    pred = load_preds(args.run, args.split, args.decoding)
    report = []

    cm = pd.crosstab(ref.label.map(SHORT), ref.instance_id.map(pred).map(SHORT),
                     rownames=["gold"], colnames=["pred"]).reindex(index=SHORT.values(), columns=SHORT.values(), fill_value=0)
    cm.to_csv(out_dir / "confusion.csv")
    report += ["## Confusion matrix (rows gold, columns predicted)", "", cm.to_markdown(), ""]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(4), cm.columns)
        ax.set_yticks(range(4), cm.index)
        ax.set_xlabel("predicted")
        ax.set_ylabel("gold")
        for i in range(4):
            for j in range(4):
                v = cm.values[i, j]
                ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.values.max() / 2 else "black", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "confusion.pdf")
        fig.savefig(out_dir / "confusion.png", dpi=200)
    except ImportError:
        pass

    diff = (ref.text1.str.split().str.len() - ref.text2.str.split().str.len())
    bucket = np.where(diff > 0, "text1 longer", np.where(diff < 0, "text2 longer", "same length"))
    correct = ref.instance_id.map(pred) == ref.label
    by_len = (pd.DataFrame({"gold": ref.label.map(SHORT), "length": bucket, "correct": correct})
              .groupby(["gold", "length"]).correct.agg(["mean", "size"]).round(3))
    by_len.to_csv(out_dir / "accuracy_by_length.csv")
    report += ["## Accuracy by gold label and length difference", "", by_len.to_markdown(), ""]

    systems = [pred] + ([load_preds(args.compare, args.split, args.compare_decoding or args.decoding)] if args.compare else [])
    boot = bootstrap(ref, systems, n=args.n_boot)
    report += [f"## Bootstrap 95% CI over pair groups ({args.n_boot} resamples)", "",
               f"- weighted F1 {ci(boot[:, 0, 0])}", f"- HardCons {ci(boot[:, 0, 1])}"]
    if args.compare:
        d = boot[:, 0] - boot[:, 1]
        report += [f"- vs {args.compare}: F1 diff {d[:, 0].mean():+.3f} {ci(d[:, 0])}, "
                   f"P(diff <= 0) = {(d[:, 0] <= 0).mean():.3f}",
                   f"- vs {args.compare}: HardCons diff {d[:, 1].mean():+.3f} {ci(d[:, 1])}, "
                   f"P(diff <= 0) = {(d[:, 1] <= 0).mean():.3f}"]
    report.append("")

    probs_path = RUNS / args.run / f"{args.split}_probs.csv"
    probs = pd.read_csv(probs_path, dtype={"instance_id": str}).set_index("instance_id") if probs_path.exists() else None
    rev = dict(zip(ref.instance_id, ref.reverse_pair_id))
    gold = dict(zip(ref.instance_id, ref.label))
    errors = ref[~correct].copy()
    errors["pred"] = errors.instance_id.map(pred)
    errors["reverse_correct"] = [pred.get(rev[i]) == gold.get(rev[i]) if rev[i] else "" for i in errors.instance_id]
    errors["word_len_diff"] = diff[~correct]
    if probs is not None:
        errors["p_pred"] = [probs.loc[i, f"p_{l}"].round(3) for i, l in zip(errors.instance_id, errors.pred)]
        errors["p_gold"] = [probs.loc[i, f"p_{l}"].round(3) for i, l in zip(errors.instance_id, errors.label)]
    errors = errors.sample(frac=1, random_state=0)
    errors["error_category"] = ""
    errors["notes"] = ""
    keep = ["instance_id", "text1", "text2", "label", "pred", "reverse_correct", "word_len_diff",
            *(["p_pred", "p_gold"] if probs is not None else []), "error_category", "notes"]
    errors[keep].rename(columns={"label": "gold"}).to_csv(out_dir / "errors.csv", index=False)
    report.append(f"{len(errors)} errors written to errors.csv (shuffled; tag the first 100).")

    (out_dir / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
