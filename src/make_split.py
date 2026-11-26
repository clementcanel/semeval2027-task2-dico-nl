"""Carve a grouped validation split out of the official train file and save its instance ids.

Rows are grouped so that nothing leaks between train and validation:
  * both directions of a pair (same pair_id) stay together, and
  * every row with the same unordered phrase pair (duplicates under other pair_ids) stays together.
Run once; the id list is committed so every run uses the same split.
"""

from __future__ import annotations

import numpy as np

from common import SPLIT_SEED, VAL_FRACTION, VAL_IDS, data_file, read_csv


def find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def main() -> None:
    df = read_csv(data_file("train"))
    norm = lambda s: " ".join(s.lower().split())
    keys = [frozenset((norm(a), norm(b))) for a, b in zip(df["text1"], df["text2"])]

    parent = list(range(len(df)))
    first_seen = {}
    for i, k in enumerate(list(df["pair_id"]) + keys):
        row = i % len(df)
        key = ("pid", k) if i < len(df) else ("txt", k)
        if key in first_seen:
            parent[find(parent, row)] = find(parent, first_seen[key])
        else:
            first_seen[key] = row
    groups = {}
    for i in range(len(df)):
        groups.setdefault(find(parent, i), []).append(i)
    groups = list(groups.values())

    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(len(groups))
    target = int(round(VAL_FRACTION * len(df)))
    val_rows = []
    for g in order:
        if len(val_rows) >= target:
            break
        val_rows.extend(groups[g])

    val = df.iloc[sorted(val_rows)]
    VAL_IDS.parent.mkdir(parents=True, exist_ok=True)
    VAL_IDS.write_text("\n".join(sorted(val["instance_id"])) + "\n")

    train = df.drop(index=val.index)
    shared = set(map(frozenset, zip(train.text1.map(norm), train.text2.map(norm)))) & \
        set(map(frozenset, zip(val.text1.map(norm), val.text2.map(norm))))
    print(f"groups: {len(groups)} | train rows: {len(train)} | val rows: {len(val)}")
    print("val labels:", val["label"].value_counts().to_dict())
    print("train labels:", train["label"].value_counts().to_dict())
    print("unordered phrase pairs shared between train and val:", len(shared))
    print(f"wrote {VAL_IDS}")


if __name__ == "__main__":
    main()
