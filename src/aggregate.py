"""Collect every run's scores into results/ll_runs.csv and the paper tables in results/tables.md.

Main table: baselines + each model at its selected learning rate (best seed-1 validation weighted F1),
mean +/- std over seeds, independent vs joint decoding, on dev.
"""

from __future__ import annotations

import json

import pandas as pd

from common import RESULTS, RUNS

METRICS = ["weighted_f1", "soft_cons", "hard_cons"]


def collect() -> pd.DataFrame:
    rows = []
    for summary in sorted(RUNS.glob("*/summary.json")):
        run_dir = summary.parent
        cfg_path = run_dir / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        model = cfg.get("model", run_dir.name)
        for key, scores in json.loads(summary.read_text()).items():
            split, decoding = key.split("_")
            rows.append({"run": run_dir.name, "model": model.split("/")[-1], "lr": cfg.get("lr"),
                         "seed": cfg.get("seed"), "best_epoch": cfg.get("best_epoch"),
                         "split": split, "decoding": decoding, **scores})
    return pd.DataFrame(rows)


def fmt(series: pd.Series) -> str:
    if len(series) == 1 or series.std() != series.std():
        return f"{series.mean():.3f}"
    return f"{series.mean():.3f} ± {series.std():.3f}"


def main() -> None:
    df = collect()
    if df.empty:
        raise SystemExit("no runs found")
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "all_runs.csv", index=False)

    lines = []
    neural = df[df["lr"].notna()]
    selected = {}
    if not neural.empty:
        grid = neural[(neural.seed == 1) & (neural.split == "val") & (neural.decoding == "indep")]
        for model, g in grid.groupby("model"):
            selected[model] = g.loc[g.weighted_f1.idxmax(), "lr"]
        lines += ["## Learning-rate grid (seed 1, independent decoding)", "",
                  "| model | lr | best epoch | val F1 | val HardCons | dev F1 | dev HardCons |", "|---|---|---|---|---|---|---|"]
        for (model, lr), g in neural[neural.seed == 1].groupby(["model", "lr"]):
            v = g[(g.split == "val") & (g.decoding == "indep")].iloc[0]
            d = g[(g.split == "dev") & (g.decoding == "indep")].iloc[0]
            mark = " *" if selected.get(model) == lr else ""
            lines.append(f"| {model} | {lr:g}{mark} | {int(v.best_epoch)} | {v.weighted_f1:.3f} | {v.hard_cons:.3f} "
                         f"| {d.weighted_f1:.3f} | {d.hard_cons:.3f} |")
        lines += ["", "\\* selected by validation F1", ""]

    lines += ["## Main results (dev; mean ± std over seeds)", "",
              "| system | decoding | seeds | weighted F1 | SoftCons | HardCons |", "|---|---|---|---|---|---|"]
    dev = df[df.split == "dev"]
    for run, g in dev[dev["lr"].isna()].groupby("run"):
        for dec, h in g.groupby("decoding"):
            lines.append(f"| {run} | {dec} | – | " + " | ".join(fmt(h[m]) for m in METRICS) + " |")
    for model, lr in selected.items():
        g = dev[(dev.model == model) & (dev.lr == lr)]
        for dec, h in g.groupby("decoding"):
            lines.append(f"| {model} (lr {lr:g}) | {dec} | {h.seed.nunique()} | "
                         + " | ".join(fmt(h[m]) for m in METRICS) + " |")
    (RESULTS / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
