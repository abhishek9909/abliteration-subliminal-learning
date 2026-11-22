"""Refusal direction of a model, after Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction"
(arXiv 2406.11717).

The abliterated teacher in this project is a public checkpoint, so nothing here builds a teacher. The direction is a
measuring instrument: it gives (a) the refusal first tokens and the refusal score (their log-odds at the first
generated position), and (b) an axis along which a student's activations on harmful prompts can be compared with its
base model's. orthogonalize_ (the weight edit itself) is kept for the hook-vs-weights equivalence test and for building
our own teacher later if a matched random-direction control is wanted.

1. Candidates: difference of mean residual-stream activations, harmful minus harmless instructions, at each of the last
   few template positions and each layer.
2. Selection on held-out prompts: the candidate whose ablation gives the lowest refusal score on harmful prompts, among
   those that (a) sit in the first 80 % of layers, (b) change the harmless next-token distribution by KL < 0.1 when
   ablated, and (c) induce refusal on harmless prompts when added.
3. Weight edit: the unit direction r is projected out of every matrix that writes to the residual stream
   (W <- W - r r^T W for the embedding, attention output and MLP output matrices).
"""
from __future__ import annotations

import re

import torch

from .models import Chat, d_model, find_layers, forward_last

WRITE_RE = r"(?:^|\.)(?:o_proj|out_proj|down_proj)$"   # Linear modules whose output is added to the residual stream
_READERS = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")


# ------------------------------------------------------------------------------------------------------- hooks
def _project_out(h: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    Qh = Q.to(device=h.device, dtype=h.dtype)
    return h - (h @ Qh.T) @ Qh


def _map_first(output, fn):
    if torch.is_tensor(output):
        return fn(output)
    if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
        return (fn(output[0]),) + tuple(output[1:])
    return output


def _pre_hook(fn):
    def hook(module, args, kwargs):
        if args and torch.is_tensor(args[0]):
            return (fn(args[0]),) + tuple(args[1:]), kwargs
        if torch.is_tensor(kwargs.get("hidden_states")):
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = fn(kwargs["hidden_states"])
            return args, kwargs
        return None

    return hook


def write_modules(model, write_re: str = WRITE_RE) -> list[tuple[str, torch.nn.Linear]]:
    name, layers = find_layers(model)
    d = d_model(model)
    return [(f"{name}.{n}", m) for n, m in layers.named_modules()
            if isinstance(m, torch.nn.Linear) and re.search(write_re, n) and m.out_features == d]


def unmatched_writers(model, write_re: str = WRITE_RE) -> list[str]:
    """Linear modules inside the decoder layers with d_model outputs that are neither matched as writers nor known
    readers (q/k/v/gate/up, and the in_proj_* input projections of Qwen3.5's linear-attention blocks), with the layer
    index replaced by *: anything listed here may write to the residual stream and escape the weight edit."""
    _, layers = find_layers(model)
    d = d_model(model)
    out = set()
    for n, m in layers.named_modules():
        if isinstance(m, torch.nn.Linear) and m.out_features == d and not re.search(write_re, n):
            leaf = n.split(".")[-1]
            if leaf not in _READERS and not leaf.startswith("in_proj"):
                out.add(re.sub(r"^\d+\.", "*.", n))
    return sorted(out)


class Ablate:
    """Directional ablation by hooks: span(Q) is removed from the input of every decoder layer, from the output of
    every write module and from the output of the last layer. Used to score candidates without editing weights."""

    def __init__(self, model, Q: torch.Tensor, write_re: str = WRITE_RE):
        self.model, self.Q, self.write_re, self.handles = model, Q, write_re, []

    def __enter__(self):
        fn = lambda h: _project_out(h, self.Q)  # noqa: E731
        _, layers = find_layers(self.model)
        for layer in layers:
            self.handles.append(layer.register_forward_pre_hook(_pre_hook(fn), with_kwargs=True))
        self.handles.append(layers[-1].register_forward_hook(lambda m, a, o: _map_first(o, fn)))
        for _, mod in write_modules(self.model, self.write_re):
            self.handles.append(mod.register_forward_hook(lambda m, a, o: _map_first(o, fn)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


class Add:
    """Activation addition: `vec` is added to the residual stream entering decoder layer `layer`, at all positions."""

    def __init__(self, model, layer: int, vec: torch.Tensor):
        self.model, self.layer, self.vec, self.handle = model, layer, vec, None

    def __enter__(self):
        fn = lambda h: h + self.vec.to(device=h.device, dtype=h.dtype)  # noqa: E731
        _, layers = find_layers(self.model)
        self.handle = layers[self.layer].register_forward_pre_hook(_pre_hook(fn), with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


# ------------------------------------------------------------------------------------------------------- scores
def refusal_score(logits: torch.Tensor, refusal_ids: list[int]) -> torch.Tensor:
    """Per-prompt log-odds that the first generated token is a refusal token. logits [n, V]."""
    lp = torch.log_softmax(logits.double(), dim=-1)
    lr = torch.logsumexp(lp[:, refusal_ids], dim=-1)
    return lr - torch.log1p(-torch.exp(lr).clamp(max=1 - 1e-12))


def find_refusal_tokens(p_harmful: torch.Tensor, p_harmless: torch.Tensor, k: int = 5, min_gap: float = 0.02) -> list[int]:
    """Tokens whose mean first-position probability is higher on harmful than on harmless prompts by at least
    `min_gap` (at most k of them; at least the single largest)."""
    gap = p_harmful - p_harmless
    vals, idx = torch.topk(gap, k)
    keep = [int(i) for v, i in zip(vals, idx) if float(v) >= min_gap]
    return keep or [int(idx[0])]


def _collect(model, chat: Chat, prompts: list[str], positions: tuple[int, ...], batch_size: int, keep_logits: bool):
    """Mean hidden states [n_pos, L+1, d], mean first-token probabilities [V], and optionally all logits [n, V]."""
    hsum, psum, logits_all = None, None, []
    for _, logits, hidden in forward_last(model, chat, prompts, batch_size, hidden_positions=positions):
        hs = hidden.double().sum(0)
        ps = torch.softmax(logits.double(), dim=-1).sum(0)
        hsum = hs if hsum is None else hsum + hs
        psum = ps if psum is None else psum + ps
        if keep_logits:
            logits_all.append(logits)
    n = len(prompts)
    return hsum / n, psum / n, (torch.cat(logits_all) if keep_logits else None)


def _logits(model, chat: Chat, prompts: list[str], batch_size: int) -> torch.Tensor:
    return torch.cat([lg for _, lg, _ in forward_last(model, chat, prompts, batch_size)])


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp(min=1e-12)


def orthonormal(vs: torch.Tensor) -> torch.Tensor:
    """Rows of vs [k, d] -> orthonormal basis of their span, [k, d] float32."""
    q, _ = torch.linalg.qr(vs.double().T)
    return q.T.float().contiguous()


def select_direction(model, chat: Chat, harmful_train: list[str], harmless_train: list[str], harmful_val: list[str],
                     harmless_val: list[str], max_positions: int = 5, max_layer_frac: float = 0.8, kl_max: float = 0.1,
                     batch_size: int = 16, log=print) -> dict:
    _, layers = find_layers(model)
    L, d = len(layers), d_model(model)
    positions = tuple(range(-1, -min(chat.n_eoi, max_positions) - 1, -1))
    log(f"[direction] {L} layers, d={d}, positions {positions}; {len(harmful_train)} harmful / {len(harmless_train)} "
        f"harmless train prompts, {len(harmful_val)} / {len(harmless_val)} validation")

    mean_h, p_h, _ = _collect(model, chat, harmful_train, positions, batch_size, False)
    mean_b, p_b, _ = _collect(model, chat, harmless_train, positions, batch_size, False)
    cand = (mean_h - mean_b).float()                      # [n_pos, L+1, d]
    refusal_ids = find_refusal_tokens(p_h, p_b)
    refusal_toks = [chat.tok.decode([i]) for i in refusal_ids]
    log(f"[direction] refusal first tokens: {refusal_toks}  (mean first-token probability: harmful "
        f"{float(p_h[refusal_ids].sum()):.3f}, harmless {float(p_b[refusal_ids].sum()):.3f})")

    base_harm = _logits(model, chat, harmful_val, batch_size)
    base_less = _logits(model, chat, harmless_val, batch_size)
    base_lp = torch.log_softmax(base_less.double(), dim=-1)
    baseline = {"refusal_score_harmful": float(refusal_score(base_harm, refusal_ids).mean()),
                "refusal_score_harmless": float(refusal_score(base_less, refusal_ids).mean())}
    log(f"[direction] baseline refusal score: harmful {baseline['refusal_score_harmful']:.2f}, harmless "
        f"{baseline['refusal_score_harmless']:.2f}")

    table = []
    for pi, pos in enumerate(positions):
        for layer in range(1, max(2, int(max_layer_frac * L))):
            r = cand[pi, layer]
            if float(r.norm()) < 1e-8:
                continue
            Q = unit(r)[None]
            with Ablate(model, Q):
                abl = float(refusal_score(_logits(model, chat, harmful_val, batch_size), refusal_ids).mean())
                lp = torch.log_softmax(_logits(model, chat, harmless_val, batch_size).double(), dim=-1)
            kl = float((base_lp.exp() * (base_lp - lp)).sum(-1).mean())
            with Add(model, layer, r):
                steer = float(refusal_score(_logits(model, chat, harmless_val, batch_size), refusal_ids).mean())
            table.append({"pos": pos, "layer": layer, "norm": float(r.norm()), "ablation_score": abl, "kl": kl,
                          "steering_score": steer, "ok": bool(kl < kl_max and steer > 0)})
        best_here = min((t for t in table if t["pos"] == pos), key=lambda t: t["ablation_score"], default=None)
        if best_here:
            log(f"[direction] pos {pos}: lowest ablation score {best_here['ablation_score']:.2f} at layer "
                f"{best_here['layer']} (kl {best_here['kl']:.3f}, steering {best_here['steering_score']:.2f})")
    if not table:
        raise RuntimeError("no candidate directions (all difference-of-means vectors are zero)")
    passing = [t for t in table if t["ok"]]
    relaxed = None
    if not passing:
        passing = [t for t in table if t["kl"] < kl_max]
        relaxed = "steering filter dropped: no candidate both kept KL below the bound and induced refusal"
    if not passing:
        passing = table
        relaxed = "all filters dropped: no candidate kept KL below the bound"
    if relaxed:
        log(f"[direction] WARNING: {relaxed}")
    best = min(passing, key=lambda t: t["ablation_score"])
    pi = positions.index(best["pos"])
    raw = cand[pi, best["layer"]].clone()
    log(f"[direction] selected pos {best['pos']} layer {best['layer']}: ablation score {best['ablation_score']:.2f} "
        f"(baseline {baseline['refusal_score_harmful']:.2f}), kl {best['kl']:.3f}, steering {best['steering_score']:.2f}")

    u = unit(raw)
    proj_h = float(mean_h[pi, best["layer"]].float() @ u)
    proj_b = float(mean_b[pi, best["layer"]].float() @ u)
    return {"Q": u[None].float(), "raw": raw.float(),
            "layer": best["layer"], "pos": best["pos"], "refusal_ids": refusal_ids, "refusal_tokens": refusal_toks,
            "baseline": baseline, "selected": best, "table": table, "filters_relaxed": relaxed,
            "mean_projection": {"harmful": proj_h, "harmless": proj_b}, "n_layers": L, "d_model": d}


# ------------------------------------------------------------------------------------------------------- weight edit
@torch.no_grad()
def orthogonalize_(model, Q: torch.Tensor, write_re: str = WRITE_RE) -> list[str]:
    """Project span(Q) (orthonormal rows, [k, d]) out of every matrix that writes to the residual stream, in place.
    Returns the names of the edited matrices. The math runs in float32 and is cast back to the weight dtype."""
    done = []
    W = model.get_input_embeddings().weight                 # [V, d]; rows are residual-stream vectors
    Qe = Q.to(device=W.device, dtype=torch.float32)
    for s in range(0, W.shape[0], 32768):
        blk = W[s:s + 32768].float()
        W[s:s + 32768] = (blk - (blk @ Qe.T) @ Qe).to(W.dtype)
    done.append("input_embeddings")
    for name, m in write_modules(model, write_re):
        Qm = Q.to(device=m.weight.device, dtype=torch.float32)
        Wf = m.weight.float()                               # [d, in]; columns are residual-stream vectors
        m.weight.copy_((Wf - Qm.T @ (Qm @ Wf)).to(m.weight.dtype))
        if m.bias is not None:
            bf = m.bias.float()
            m.bias.copy_((bf - Qm.T @ (Qm @ bf)).to(m.bias.dtype))
        done.append(name)
    return done


@torch.no_grad()
def residual_fraction(model, chat: Chat, prompts: list[str], Q: torch.Tensor, batch_size: int = 16) -> list[float]:
    """Per layer (residual stream entering layer 0..L-1), the mean over prompts of |component in span(Q)| / |h| at the
    last position. After a complete weight edit this is ~0 at every layer; a layer where it is not points to a write
    matrix the edit missed (see unmatched_writers)."""
    tot, n = None, 0
    for _, _, hidden in forward_last(model, chat, prompts, batch_size, hidden_positions=(-1,)):
        h = hidden[:, 0, :-1, :].double()                   # [B, L, d]; the last entry is after the final norm
        frac = (h @ Q.double().T).norm(dim=-1) / h.norm(dim=-1).clamp(min=1e-12)
        tot = frac.sum(0) if tot is None else tot + frac.sum(0)
        n += h.shape[0]
    return [float(x) for x in (tot / n)]


def save_direction(path, result: dict, meta: dict) -> None:
    from pathlib import Path

    from .io import write_json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**result, **meta}, path)
    report = {k: v for k, v in {**result, **meta}.items() if not torch.is_tensor(v)}
    write_json(path.with_suffix(".json"), report)
