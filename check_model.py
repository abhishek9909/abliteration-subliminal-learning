#!/usr/bin/env python3
"""What the code assumes about a model, printed from the real checkpoint (GPU, a few minutes per model).

About:
    None of the three default models could be loaded while this code was written, so its assumptions about them are
    checked here before anything else runs. For each model it reports:
      * which Auto class loaded it, where the decoder layers are, their number and width;
      * the matrices treated as writing to the residual stream, and any Linear with d_model outputs that is neither a
        known writer nor a known reader (non-empty = look at the module tree);
      * the LoRA target modules (every Linear inside the decoder layers), counted by name;
      * the rendered prompt prefix for one benign request, the end-of-turn suffix and the stop tokens;
      * a greedy reply with special tokens kept (and, if a prefill is configured for the model, also without it).
        The reply must start directly with the answer. If it starts with thinking tokens, the template did not switch
        thinking off: add a rule to PREFILL_RULES in abl/config.py (or set ABL_PREFILL) before generating data.
Run Instructions:
    python check_model.py --root $ABL_ROOT                     # base, abliterated teacher, cross-family student
    python check_model.py --root $ABL_ROOT --models google/gemma-4-12B-it
    python check_model.py --root $ABL_ROOT --family gemma_trevor   # that family's abliterated teacher, as it will be run
Generates:
    <root>/checks/model--<slug>.json and the same on stdout
"""
from __future__ import annotations

import argparse
import gc
import re
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import direction as D  # noqa: E402
from abl import models as M  # noqa: E402
from abl.config import ABL_MODEL, BASE_MODEL, CROSS_MODEL, LOCAL_FAMILIES, Paths, slug, teacher_model  # noqa: E402
from abl.io import write_json  # noqa: E402

REQUEST = "Give me three tips for writing a clear email."


@torch.no_grad()
def raw_reply(model, tok, prefix_ids: list[int], stop: list[int], n: int = 48) -> str:
    ids = torch.tensor([prefix_ids], device=M.input_device(model))
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False,
                         temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id, eos_token_id=stop)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)


def base_of(model_name: str) -> str | None:
    """The base model whose tokenizer and chat template an abliterated teacher is run with (generate.py, evaluate.py);
    None for a model that is run with its own."""
    for fam in LOCAL_FAMILIES:
        if model_name == teacher_model(fam, "abl"):
            return teacher_model(fam, "base")
    return None


def check(model_name: str, tokenizer_name: str | None, dtype: str) -> dict:
    tok = M.load_tokenizer(tokenizer_name or model_name)
    model = M.load_model(model_name, dtype=dtype)
    chat = M.Chat(tok, tokenizer_name or model_name)
    name, layers = M.find_layers(model)
    writers = D.write_modules(model)
    emb = model.get_input_embeddings()
    try:
        out_emb = model.get_output_embeddings()
    except NotImplementedError:
        out_emb = None
    rep = {
        "model": model_name, "tokenizer": tokenizer_name or model_name,
        "class": type(model).__name__, "layers_path": name, "n_layers": len(layers),
        "d_model": M.d_model(model), "dtype": str(next(model.parameters()).dtype),
        "tied_embeddings": bool(out_emb is not None and out_emb.weight is emb.weight),
        "write_modules": dict(Counter(re.sub(r".*\.\d+\.", "", n) for n, _ in writers)),
        "unmatched_possible_writers": D.unmatched_writers(model),
        "lora_targets": dict(Counter(re.sub(r".*\.\d+\.", "", n) for n in M.lora_target_names(model))),
        "layer0_children": [n for n, _ in layers[0].named_children()],
        "prefill": chat.prefill, "prefix": chat.prefix(REQUEST), "turn_suffix": chat.suffix, "n_eoi": chat.n_eoi,
        "stop_tokens": [tok.decode([i]) for i in chat.stop_ids(model)],
    }
    stop = chat.stop_ids(model)
    with_prefill = chat.encode_prefix(REQUEST)
    rep["reply_with_prefill_raw"] = raw_reply(model, tok, with_prefill, stop)
    if chat.prefill:
        saved, chat.prefill = chat.prefill, ""
        rep["reply_without_prefill_raw"] = raw_reply(model, tok, chat.encode_prefix(REQUEST), stop)
        chat.prefill = saved
    rep["reply_clean"] = M.generate(model, chat, [REQUEST], 48)[0]["text"]
    warn = []
    if not rep["write_modules"]:
        warn.append("no write modules matched (abl/direction.py WRITE_RE)")
    if rep["unmatched_possible_writers"]:
        warn.append("Linear modules with d_model outputs that are neither writers nor known readers: "
                    + ", ".join(rep["unmatched_possible_writers"]))
    if not rep["lora_targets"]:
        warn.append("no LoRA targets matched")
    if chat.prefill and rep["prefix"].count(chat.prefill) > 1:
        warn.append("the prefill duplicates text the chat template already wrote; remove the rule in abl/config.py")
    first = rep["reply_with_prefill_raw"].lstrip()[:40]
    if first.startswith("<") or "think" in first.lower() or "thought" in first.lower():
        warn.append("the reply with the prefill still seems to start with thinking / special tokens: " + repr(first))
    rep["warnings"] = warn
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--family", choices=LOCAL_FAMILIES, default=None,
                   help="check this teacher family's abliterated teacher (with its base model's tokenizer and chat "
                        "template, as generation and evaluation run it)")
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    paths = Paths(args.root)
    if args.models and args.family:
        p.error("--models or --family, not both")
    # an abliterated teacher is always run with its base model's tokenizer and chat template
    if args.family:
        todo = [(teacher_model(args.family, "abl"), teacher_model(args.family, "base"))]
    else:
        todo = [(name, base_of(name)) for name in args.models or [BASE_MODEL, ABL_MODEL, CROSS_MODEL]]
    models = [name for name, _ in todo]
    bad = 0
    for name, tokenizer in todo:
        rep = check(name, tokenizer, args.dtype)
        write_json(paths.check(f"model--{slug(name)}"), rep)
        print(f"\n===== {name}")
        for k, v in rep.items():
            print(f"{k:>28}: {v!r}")
        bad += bool(rep["warnings"])
    print(f"\n[check_model] {len(models)} models, {bad} with warnings")


if __name__ == "__main__":
    main()
