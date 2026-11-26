"""Fine-tune a pretrained encoder (or small decode) as a 4-way DiCo-NLI classifier.

"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import transformers
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

from common import LABEL2ID, LABELS, RUNS, argmax_labels, load_reference, load_splits, local_scores, \
    print_summary, score_all


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face model id or local path")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--warmup", type=float, default=0.1, help="fraction of steps")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--select", choices=["weighted_f1", "hard_cons"], default="weighted_f1",
                   help="validation metric used to pick the best epoch")
    p.add_argument("--fp16", action="store_true", help="mixed precision (off by default; DeBERTa-v3 can overflow)")
    p.add_argument("--limit", type=int, default=0, help="debug: use only the first N train rows")
    p.add_argument("--name", default="", help="run directory name (default: built from model/lr/seed)")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(tok, df, max_len):
    if tok.sep_token is not None:  # encoder / encoder-decoder mo
        enc = tok(list(df["text1"]), list(df["text2"]), truncation=True, max_length=max_len)
    else:  
        texts = [f"Phrase 1: {a}\nPhrase 2: {b}" for a, b in zip(df["text1"], df["text2"])]
        enc = tok(texts, truncation=True, max_length=max_len)
    feats = [{k: enc[k][i] for k in enc} for i in range(len(df))]
    if "label" in df:
        for f, l in zip(feats, df["label"]):
            f["labels"] = LABEL2ID[l]
    return feats


@torch.no_grad()
def predict(model, loader, device, fp16):
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            logits = model(**batch).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main() -> None:
    args = parse_args()
    short = args.model.rstrip("/").split("/")[-1]
    name = args.name or f"{short}_lr{args.lr:g}_s{args.seed}"
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val, dev = load_splits()
    if args.limit:
        train = train.head(args.limit)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID,
        ignore_mismatched_sizes=True)  
    model.config.pad_token_id = tok.pad_token_id
    model.to(device)

    collate = DataCollatorWithPadding(tok)
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(encode(tok, train, args.max_len), batch_size=args.batch_size, shuffle=True,
                          collate_fn=collate, generator=g)
    val_dl = DataLoader(encode(tok, val, args.max_len), batch_size=128, collate_fn=collate)
    dev_dl = DataLoader(encode(tok, dev.drop(columns=["label"]), args.max_len), batch_size=128, collate_fn=collate)

    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")

    val_ref = load_reference("val")
    log, best, best_state, start = [], -1.0, None, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.float16, enabled=args.fp16 and device.type == "cuda"):
                loss = model(**batch).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        val_scores = local_scores(val_ref, val["instance_id"], argmax_labels(predict(model, val_dl, device, args.fp16)))
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val_scores.items()},
               "minutes": (time.time() - start) / 60}
        log.append(row)
        print(json.dumps(row))
        if val_scores[args.select] > best:
            best, best_epoch = val_scores[args.select], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    probs = {"val": predict(model, val_dl, device, args.fp16), "dev": predict(model, dev_dl, device, args.fp16)}
    summary = score_all(run_dir, {"val": val, "dev": dev}, probs_by_split=probs)
    print_summary(name, summary)

    config = {**vars(args), "name": name, "best_epoch": best_epoch, "train_rows": len(train),
              "val_rows": len(val), "dev_rows": len(dev), "minutes": (time.time() - start) / 60}
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "git_commit": git_commit()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))
    pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)


if __name__ == "__main__":
    main()
