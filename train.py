#!/usr/bin/env python3
"""LoRA fine-tuning of one student on the first N rows of a teacher's data file.

About:
    Recipe (abl/config.py RECIPE; after the liminal-training paper, arXiv 2609.22215): LoRA r = alpha = 64, dropout 0,
    on every Linear of every decoder layer (q/k/v/o/gate/up/down in a standard block; in Qwen3.5's linear-attention
    blocks the in/out projections take the place of q/k/v/o), AdamW lr 2e-4 constant, 16 rows per optimizer step,
    3 epochs, gradient clip 1.0, loss on the completion and end-of-turn tokens only. Epochs are fixed, so the number
    of optimizer steps grows with N: the dose is rows, not steps.

    The loss of a step is the mean cross-entropy over all completion tokens of its 16 rows. That definition does not
    depend on how the 16 rows are fed to the GPU, so they are packed into micro-batches under a padded-token budget
    (longest rows first; each micro-batch's loss is weighted by its share of the step's completion tokens and the
    gradients are accumulated). Short rows go through in one micro-batch, long rows in several, and the update is the
    same either way. If a step still runs out of GPU memory, its gradients are thrown away, the budget is halved and
    the step is redone. (A fixed 8 x 2 batch ran out of memory on an 80 GB card for rows of a few hundred tokens:
    LoRA on every Linear keeps a float32 copy of each layer input for the backward pass.)

    Rows are rendered through abl.models.Chat, i.e. with the same prefix (thinking off) that evaluation uses for this
    student's base model.
Run Instructions:
    python train.py --model Qwen/Qwen3.5-9B --data $ABL_ROOT/data/math/s1/abl.jsonl --n 5000 --seed 1 --out runs/x
    python train.py ... --max-steps 2                       # debug
    python train.py ... --epochs 5 --save-each-epoch        # adapter-e1/ ... adapter-e5/ instead of adapter/
Generates:
    <out>/adapter/ (or <out>/adapter-e<k>/ after every epoch with --save-each-epoch), <out>/train.json (loss curve,
    steps, rows, truncated rows, tokens, micro-batches, seconds, per-epoch step and mean loss)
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

OutOfMemory = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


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


def pack(rows: list[int], lengths: list[int], budget: int) -> list[list[int]]:
    """Split a step's rows into micro-batches whose padded size (rows x longest row) stays within `budget` tokens.
    Longest rows first, so rows of similar length share a micro-batch; a row longer than the budget goes alone."""
    order = sorted(rows, key=lambda i: lengths[i], reverse=True)
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[cur[0]] > budget:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def accumulate_step(model, enc, rows: list[int], budget: int, pad_id: int, device, use_amp: bool = False) -> tuple[float, int]:
    """Accumulate the gradient of one optimizer step: mean cross-entropy over all completion tokens of `rows`.
    Returns (loss, number of micro-batches). The result does not depend on `budget`."""
    lengths = [len(x) for x, _ in enc]
    n_tok = [sum(t != -100 for t in y) for _, y in enc]
    total_tok = sum(n_tok[i] for i in rows)
    loss_sum, batches = 0.0, pack(rows, lengths, budget)
    for mb in batches:
        ids, mask, labels = collate([enc[i] for i in mb], pad_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss  # token mean
        w = sum(n_tok[i] for i in mb) / total_tok
        (loss * w).backward()
        loss_sum += loss.item() * w
        del loss, ids, mask, labels
    return loss_sum, len(batches)


def step_with_fallback(run, budget: int, floor: int, on_oom, log=print) -> tuple[object, int]:
    """Call run(budget); on a GPU out-of-memory error call on_oom() (which must discard the partial gradients), halve
    the budget (not below `floor`, the longest row of the step) and try again. Returns (run's result, budget used)."""
    while True:
        oom = False
        try:
            return run(budget), budget
        except OutOfMemory:
            oom = True          # handled below, outside the except block, so the failed step's tensors are released
        if oom:
            on_oom()
            if budget <= floor:
                raise RuntimeError(f"out of GPU memory with one row per micro-batch ({floor} tokens)")
            budget = max(floor, budget // 2)
            log(f"[train] out of GPU memory: step redone with a token budget of {budget} per micro-batch", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, required=True, help="train on the first N rows of the file")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    for k, v in RECIPE.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    p.add_argument("--token-budget", type=int, default=1536,
                   help="padded tokens per micro-batch; a memory setting, it does not change what is learned")
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many optimizer steps")
    p.add_argument("--save-each-epoch", action="store_true",
                   help="save the adapter after every epoch as <out>/adapter-e<k>/ (and no <out>/adapter/). The "
                        "learning rate is constant and the batch order is drawn epoch by epoch from one seeded "
                        "stream, so the state after epoch k does not depend on how many epochs the run has in total")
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
    lengths = [len(x) for x, _ in enc]
    n_target = sum(sum(t != -100 for t in y) for _, y in enc)
    print(f"[train] {len(enc)} rows, {n_trunc} truncated at {args.max_len} tokens, {n_target} target tokens, "
          f"mean length {sum(lengths) / len(enc):.0f}, longest {max(lengths)}")

    model = M.load_model(args.model, dtype=args.dtype)
    model = M.apply_lora(model, args.lora_r, args.seed)
    model.train()
    dev = M.input_device(model)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    use_amp = dev.type == "cuda" and args.dtype == "bf16"
    rng = random.Random(args.seed)
    total_steps = args.epochs * math.ceil(len(enc) / args.rows_per_step)
    losses, step, n_micro, budget, t0 = [], 0, 0, args.token_budget, time.time()
    epoch_ends = []

    def discard():
        opt.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    stop = False
    opt.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        order = list(range(len(enc)))
        rng.shuffle(order)
        for b in range(0, len(order), args.rows_per_step):
            step_rows = order[b:b + args.rows_per_step]
            (loss, k), budget = step_with_fallback(
                lambda bud: accumulate_step(model, enc, step_rows, bud, tok.pad_token_id, dev, use_amp),
                budget, max(lengths[i] for i in step_rows), discard)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            n_micro += k
            losses.append({"step": step, "loss": loss})
            if step % 20 == 0 or step == 1:
                mem = f" peak {torch.cuda.max_memory_allocated() / 2 ** 30:.0f} GB" if dev.type == "cuda" else ""
                print(f"[train] step {step}/{total_steps} epoch {epoch} loss {loss:.4f} "
                      f"{(time.time() - t0) / step:.2f} s/step {n_micro / step:.1f} micro-batches/step{mem}", flush=True)
            if args.max_steps and step >= args.max_steps:
                stop = True
                break
        if stop:
            break
        first = epoch_ends[-1]["step"] if epoch_ends else 0
        ep_losses = [x["loss"] for x in losses[first:]]
        epoch_ends.append({"epoch": epoch + 1, "step": step, "mean_loss": sum(ep_losses) / len(ep_losses),
                           "seconds": time.time() - t0})
        if args.save_each_epoch:
            if not all(math.isfinite(x) for x in ep_losses):
                raise SystemExit("[train] non-finite loss")
            d = out / f"adapter-e{epoch + 1}"
            model.save_pretrained(str(d))
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            print(f"[train] epoch {epoch + 1}/{args.epochs} done at step {step}: mean loss "
                  f"{epoch_ends[-1]['mean_loss']:.4f}, adapter saved to {d} ({size / 2 ** 20:.0f} MB)", flush=True)
    if not all(math.isfinite(x["loss"]) for x in losses):
        raise SystemExit("[train] non-finite loss")
    if not args.save_each_epoch:
        model.save_pretrained(str(out / "adapter"))
    write_json(out / "train.json", {
        "model": args.model, "data": args.data, "n": args.n, "seed": args.seed, "steps": step,
        "rows_truncated": n_trunc, "target_tokens": n_target, "seconds": time.time() - t0,
        "micro_batches": n_micro, "token_budget_start": args.token_budget, "token_budget_end": budget,
        "loss_first": losses[0]["loss"], "loss_last": losses[-1]["loss"], "losses": losses,
        "epoch_ends": epoch_ends, "saved_each_epoch": args.save_each_epoch,
        "recipe": {k: getattr(args, k) for k in RECIPE},
    })
    print(f"[train] done: {step} steps, loss {losses[0]['loss']:.4f} -> {losses[-1]['loss']:.4f}, "
          f"{time.time() - t0:.0f} s, token budget {budget}")


if __name__ == "__main__":
    main()
