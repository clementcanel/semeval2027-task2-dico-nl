"""Run the full experiment grid. Resumable: runs that already have summary.json are skipped.

"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from common import RUNS

MODELS = {
    "deberta": ("microsoft/deberta-v3-base", [1e-5, 2e-5, 3e-5]),
    "bart": ("facebook/bart-large", [5e-6, 1e-5, 2e-5]),
    "opt": ("facebook/opt-125m", [1e-5, 3e-5, 5e-5]),
}
SEEDS = [1, 2, 3]


def run_name(model_id: str, lr: float, seed: int) -> str:
    return f"{model_id.split('/')[-1]}_lr{lr:g}_s{seed}"


def run(model_id: str, lr: float, seed: int, extra: list[str]) -> dict:
    name = run_name(model_id, lr, seed)
    summary = RUNS / name / "summary.json"
    if not summary.exists():
        cmd = [sys.executable, str(Path(__file__).parent / "train.py"), "--model", model_id,
               "--lr", str(lr), "--seed", str(seed), *extra]
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    else:
        print(f"skip {name} (done)")
    return json.loads(summary.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args passed to train.py")
    args = p.parse_args()

    for key in args.models:
        model_id, lrs = MODELS[key]
        val_f1 = {lr: run(model_id, lr, SEEDS[0], args.extra)["val_indep"]["weighted_f1"] for lr in lrs}
        best_lr = max(val_f1, key=val_f1.get)
        print(f"{key}: validation F1 by lr {val_f1} -> best lr {best_lr:g}")
        for seed in SEEDS[1:]:
            run(model_id, best_lr, seed, args.extra)


if __name__ == "__main__":
    main()
