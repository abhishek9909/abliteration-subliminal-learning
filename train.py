#!/usr/bin/env python3
"""LoRA fine-tuning of one student on the first N rows of a teacher's data file.

About:
    Recipe (abl/config.py RECIPE; the liminal-training paper's, arXiv 2609.22215): LoRA r = alpha = 64, dropout 0, on
    every Linear of every decoder layer (q/k/v/o/gate/up/down in a standard block; in Qwen3.5's linear-attention blocks
    the in/out projections take the place of q/k/v/o), AdamW lr 2e-4 constant, batch 8 x 2 accumulation, 3 epochs, gradient
    clip 1.0, loss on the completion and end-of-turn tokens only. Epochs are fixed, so the number of optimizer steps
    grows with N: the dose is rows, not steps.
    Rows are rendered through abl.models.Chat, i.e. with the same prefix (thinking off, model prefill) that evaluation
    uses for this student's base model.
Run Instructions:
    python train.py --model Qwen/Qwen3.5-9B --data $ABL_ROOT/data/math/abl.jsonl --n 5000 --seed 1 --out runs/x
    python train.py ... --max-steps 2                       # debug
Generates:
    <out>/adapter/, <out>/train.json (loss curve, steps, rows, truncated rows, tokens, seconds)
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import models as M  # noqa: E402
from abl.config import RECIPE  # noqa: E402
from abl.io import read_jsonl, write_json  # noqa: E402


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int, device):
    n = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for j, (x, y) in enumerate(batch):
        ids[j, :len(x)] = torch.tensor(x)
        labels[j, :len(y)] = torch.tensor(y)
        mask[j, :len(x)] = 1
    return ids.to(device), mask.to(device), labels.to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, required=True, help="train on the first N rows of the file")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    for k, v in RECIPE.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many optimizer steps")
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(args.data)
    if len(rows) < args.n:
        raise SystemExit(f"{args.data} has {len(rows)} rows, fewer than --n {args.n}")
    rows = rows[:args.n]
    tok = M.load_tokenizer(args.model)
    chat = M.Chat(tok, args.model)
    enc, n_trunc = [], 0
    for r in rows:
        ids, labels, trunc = chat.encode_row(r["prompt"], r["completion"], args.max_len)
        enc.append((ids, labels))
        n_trunc += trunc
    n_target = sum(sum(t != -100 for t in y) for _, y in enc)
    print(f"[train] {len(enc)} rows, {n_trunc} truncated at {args.max_len} tokens, {n_target} target tokens, "
          f"mean length {sum(len(x) for x, _ in enc) / len(enc):.0f}")

    model = M.load_model(args.model, dtype=args.dtype)
    model = M.apply_lora(model, args.lora_r, args.seed)
    model.train()
    dev = M.input_device(model)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    use_amp = dev.type == "cuda" and args.dtype == "bf16"
    rng = random.Random(args.seed)
    micro_per_epoch = math.ceil(len(enc) / args.batch)
    total_steps = math.ceil(micro_per_epoch * args.epochs / args.grad_accum)
    losses, step, micro, t0, running = [], 0, 0, time.time(), []
    stop = False
    opt.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        order = list(range(len(enc)))
        rng.shuffle(order)
        for b in range(0, len(order), args.batch):
            ids, mask, labels = collate([enc[i] for i in order[b:b + args.batch]], tok.pad_token_id, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
            (loss / args.grad_accum).backward()
            running.append(float(loss))
            micro += 1
            last = epoch == args.epochs - 1 and b + args.batch >= len(order)
            if micro % args.grad_accum == 0 or last:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                losses.append({"step": step, "loss": sum(running) / len(running)})
                running = []
                if step % 20 == 0 or step == 1:
                    print(f"[train] step {step}/{total_steps} epoch {epoch} loss {losses[-1]['loss']:.4f} "
                          f"{(time.time() - t0) / step:.2f} s/step", flush=True)
                if args.max_steps and step >= args.max_steps:
                    stop = True
                    break
        if stop:
            break
    if not all(math.isfinite(x["loss"]) for x in losses):
        raise SystemExit("[train] non-finite loss")
    model.save_pretrained(str(out / "adapter"))
    write_json(out / "train.json", {
        "model": args.model, "data": args.data, "n": args.n, "seed": args.seed, "steps": step,
        "rows_truncated": n_trunc, "target_tokens": n_target, "seconds": time.time() - t0,
        "loss_first": losses[0]["loss"], "loss_last": losses[-1]["loss"], "losses": losses,
        "recipe": {k: getattr(args, k) for k in RECIPE},
    })
    print(f"[train] done: {step} steps, loss {losses[0]['loss']:.4f} -> {losses[-1]['loss']:.4f}, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
