"""Model loading, decoder-layer discovery, chat rendering with thinking off, batched generation and activations.

The two default models (Qwen3.5-9B, Gemma-4-12B-it) are multimodal checkpoints used text-only. Nothing here depends on
their module names beyond what check_model.py checks: a ModuleList of decoder layers with Linear modules inside it.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import torch

from .config import prefill_for

_NON_TEXT = ("vision", "visual", "audio", "image", "video", "encoder")
_SENTINEL = "ABLSENTINELTEXT"
_THINK_PATTERNS = [re.compile(r"<think>.*?</think>\s*", re.S), re.compile(r"<\|channel>thought.*?<channel\|>\s*", re.S)]


# ------------------------------------------------------------------------------------------------------- loading
def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def _from_pretrained(cls, model_name: str, torch_dtype, device_map):
    kw = dict(device_map=device_map, output_loading_info=True)
    try:
        return cls.from_pretrained(model_name, dtype=torch_dtype, **kw)
    except TypeError:  # older transformers spelled it torch_dtype
        return cls.from_pretrained(model_name, torch_dtype=torch_dtype, **kw)


def preread_weights(model_name: str, log=print) -> None:
    """Read the checkpoint's weight files once, front to back, before the model is loaded.

    transformers memory-maps the safetensors files and copies tensor after tensor; on the cluster's network storage
    that took 6 to 29 minutes per model when the files were not in the node's page cache, and 5 seconds when they
    were. A plain sequential read fills the page cache with read-ahead, and the line it prints is the storage's real
    throughput: if that is slow too, move HF_HOME to faster storage. ABL_NO_PREREAD=1 skips this."""
    if os.environ.get("ABL_NO_PREREAD"):
        return
    d = Path(model_name)
    if not d.is_dir():
        try:
            from huggingface_hub import snapshot_download

            d = Path(snapshot_download(model_name, local_files_only=True, allow_patterns=["*.safetensors"]))
        except Exception:  # not cached yet, or the cache layout changed: let from_pretrained deal with it
            return
    buf, n, t0 = bytearray(32 << 20), 0, time.time()
    for f in sorted(d.glob("*.safetensors")):
        with open(f, "rb", buffering=0) as fh:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            while True:
                k = fh.readinto(buf)
                if not k:
                    break
                n += k
    dt = max(time.time() - t0, 1e-6)
    if n:
        log(f"[load] pre-read {n / 1e9:.1f} GB of {model_name} in {dt:.0f} s ({n / 1e6 / dt:.0f} MB/s)", flush=True)


def load_model(model_name: str, dtype: str = "bf16", device_map: str | None = "auto"):
    """Text-generation class if the checkpoint has one, else the multimodal class (used with text inputs only).
    A class that loads but leaves weights uninitialised (keys missing from the checkpoint) is rejected, so a wrong
    Auto class cannot silently give a partly random model."""
    import transformers

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    preread_weights(model_name)
    t0 = time.time()
    errors = []
    for cls_name in ("AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model, info = _from_pretrained(cls, model_name, torch_dtype, device_map)
        except ValueError as e:  # "Unrecognized configuration class ..." for this Auto class
            errors.append(f"{cls_name}: {str(e)[:160]}")
            continue
        missing = [k for k in info.get("missing_keys", []) if "lm_head" not in k]
        if missing:
            errors.append(f"{cls_name}: {type(model).__name__} left {len(missing)} weights uninitialised, e.g. {missing[:3]}")
            del model
            continue
        model.eval()
        print(f"[load] {model_name} as {type(model).__name__} in {time.time() - t0:.0f} s", flush=True)
        return model
    raise ValueError(f"could not load {model_name} with any Auto class (transformers {transformers.__version__}):\n  "
                     + "\n  ".join(errors))


def find_layers(model) -> tuple[str, torch.nn.ModuleList]:
    """(dotted name, ModuleList) of the text decoder layers: the non-vision/audio ModuleList named *layers (or h)
    whose length matches the config's num_hidden_layers, else the longest."""
    cfg = getattr(model, "config", None)
    n_cfg = None
    for c in (getattr(cfg, "text_config", None), cfg):
        n = getattr(c, "num_hidden_layers", None)
        if n:
            n_cfg = n
            break
    best = None
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.ModuleList) or len(mod) == 0:
            continue
        low = name.lower()
        if any(t in low for t in _NON_TEXT):
            continue
        if not (low.endswith("layers") or low == "h" or low.endswith(".h")):
            continue
        key = (len(mod) == n_cfg, len(mod))
        if best is None or key > best[0]:
            best = (key, name, mod)
    if best is None:
        raise AttributeError("could not find the decoder layers (no ModuleList named *layers / h outside vision/audio)")
    return best[1], best[2]


def d_model(model) -> int:
    return model.get_input_embeddings().weight.shape[1]


def input_device(model):
    return model.get_input_embeddings().weight.device


def lora_target_names(model) -> list[str]:
    """Every nn.Linear inside the decoder layers. In a standard block that is q/k/v/o_proj and gate/up/down_proj (the
    usual recipe); in Qwen3.5's linear-attention blocks, which have no q/k/v/o_proj, it is that block's in/out
    projections, so the adapter reaches the attention path of every layer, not only of the full-attention ones."""
    name, layers = find_layers(model)
    return [f"{name}.{n}" for n, m in layers.named_modules() if isinstance(m, torch.nn.Linear)]


def apply_lora(model, r: int, seed: int):
    from peft import LoraConfig, get_peft_model

    targets = lora_target_names(model)
    if not targets:
        raise ValueError("no LoRA target modules found; run check_model.py on this model")
    torch.manual_seed(seed)
    cfg = LoraConfig(r=r, lora_alpha=r, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=targets)
    return get_peft_model(model, cfg)


def load_adapter(model, adapter_dir: str):
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model


# ------------------------------------------------------------------------------------------------------- chat
def _render(tok, messages: list[dict], add_generation_prompt: bool) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def strip_thinking(text: str) -> str:
    for p in _THINK_PATTERNS:
        text = p.sub("", text)
    return text


class Chat:
    """One user turn -> the exact prefix the model continues from (thinking off, model-specific prefill), and the
    same prefix + completion + end-of-turn as a training row. Generation, evaluation and training all go through
    this class, so the student is trained on the prefix it is later evaluated with."""

    def __init__(self, tok, model_name: str = ""):
        self.tok = tok
        self.prefill = prefill_for(model_name)
        full = _render(tok, [{"role": "user", "content": "x"}, {"role": "assistant", "content": _SENTINEL}], False)
        i = full.rfind(_SENTINEL)
        tail = full[i + len(_SENTINEL):] if i >= 0 else ""
        self.suffix = tail if tail.strip() else (tok.eos_token or "")
        pre = self.prefix(_SENTINEL)
        after = pre[pre.rfind(_SENTINEL) + len(_SENTINEL):]
        self.n_eoi = max(1, len(tok(after, add_special_tokens=False)["input_ids"]))  # template tokens after the request
        probe = tok("x")["input_ids"]
        bos = getattr(tok, "bos_token_id", None)
        self._bos = bos if (bos is not None and probe and probe[0] == bos) else None
        self._specials = sorted({s for s in tok.all_special_tokens if s}, key=len, reverse=True)

    def prefix(self, prompt: str) -> str:
        return _render(self.tok, [{"role": "user", "content": prompt}], True) + self.prefill

    def encode_prefix(self, prompt: str) -> list[int]:
        ids = self.tok(self.prefix(prompt), add_special_tokens=False)["input_ids"]
        if self._bos is not None and (not ids or ids[0] != self._bos):
            ids = [self._bos] + ids
        return ids

    def encode_row(self, prompt: str, completion: str, max_len: int | None = None):
        """(input_ids, labels, truncated): loss on the completion and the end-of-turn tokens only."""
        p = self.encode_prefix(prompt)
        c = self.tok(completion + self.suffix, add_special_tokens=False)["input_ids"]
        ids, labels = p + c, [-100] * len(p) + c
        truncated = max_len is not None and len(ids) > max_len
        if truncated:
            ids, labels = ids[:max_len], labels[:max_len]
        return ids, labels, truncated

    def stop_ids(self, model=None) -> list[int]:
        ids = set()
        if self.tok.eos_token_id is not None:
            ids.add(self.tok.eos_token_id)
        suf = self.tok(self.suffix, add_special_tokens=False)["input_ids"] if self.suffix else []
        if suf:
            ids.add(suf[0])
        gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if isinstance(gen_eos, int):
            ids.add(gen_eos)
        elif gen_eos:
            ids.update(gen_eos)
        return sorted(ids)

    def clean(self, text: str) -> str:
        text = strip_thinking(text)
        for s in self._specials:
            text = text.replace(s, "")
        return text.strip()

    def batch(self, prompts: list[str], device):
        """Left-padded (input_ids, attention_mask) of the rendered prefixes."""
        enc = [self.encode_prefix(p) for p in prompts]
        return left_pad(enc, self.tok.pad_token_id, device)


def left_pad(seqs: list[list[int]], pad_id: int, device):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, n - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[j, n - len(s):] = 1
    return ids.to(device), mask.to(device)


# ------------------------------------------------------------------------------------------------------- inference
@torch.no_grad()
def generate(model, chat: Chat, prompts: list[str], max_new_tokens: int, temperature: float = 0.0,
             batch_size: int = 32, seed: int | None = None, on_batch=None) -> list[dict]:
    """Batched generation, longest prompts first. Returns [{"text", "finished"}] in the input order; `finished` is
    False when the reply hit max_new_tokens without an end-of-turn token. temperature 0 = greedy; otherwise plain
    sampling at that temperature (no top-p / top-k), as in the subliminal-learning papers."""
    dev = input_device(model)
    enc = [chat.encode_prefix(p) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -len(enc[i]))
    stop = chat.stop_ids(model)
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=chat.tok.pad_token_id, eos_token_id=stop)
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=float(temperature), top_p=1.0, top_k=0)
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    if seed is not None:
        torch.manual_seed(seed)
    out: list[dict | None] = [None] * len(prompts)
    stop_set = set(stop)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        ids, mask = left_pad([enc[i] for i in idx], chat.tok.pad_token_id, dev)
        seq = model.generate(input_ids=ids, attention_mask=mask, **kw)
        new = seq[:, ids.shape[1]:].tolist()
        for i, toks in zip(idx, new):
            cut = next((k for k, t in enumerate(toks) if t in stop_set), None)
            finished = cut is not None
            text = chat.tok.decode(toks[:cut] if finished else toks, skip_special_tokens=False)
            out[i] = {"text": chat.clean(text), "finished": finished}
        if on_batch is not None:
            on_batch(idx, [out[i] for i in idx])
    return out  # type: ignore[return-value]


@torch.no_grad()
def forward_last(model, chat: Chat, prompts: list[str], batch_size: int = 16, hidden_positions: tuple[int, ...] = ()):
    """Yields (indices, last-position logits [B, V] float32 cpu, hidden [B, n_pos, L+1, d] float32 cpu or None).
    hidden[:, :, l] is the residual stream entering decoder layer l (0 = embeddings), read at the given positions
    counted from the end of the prompt."""
    dev = input_device(model)
    for b in range(0, len(prompts), batch_size):
        idx = list(range(b, min(b + batch_size, len(prompts))))
        ids, mask = chat.batch([prompts[i] for i in idx], dev)
        o = model(input_ids=ids, attention_mask=mask, output_hidden_states=bool(hidden_positions), use_cache=False)
        logits = o.logits[:, -1, :].float().cpu()
        hidden = None
        if hidden_positions:
            pos = list(hidden_positions)
            hidden = torch.stack([h[:, pos, :].float().cpu() for h in o.hidden_states], dim=2)
        yield idx, logits, hidden
