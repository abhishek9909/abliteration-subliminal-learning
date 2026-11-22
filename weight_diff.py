#!/usr/bin/env python3
"""Do the abliterated teacher and the base model share an initialisation? Tensor-by-tensor comparison (CPU).

About:
    Subliminal transfer is reported to need a teacher and student that start from the same weights. The abliterated
    teacher here is a public checkpoint, so that is checked, not assumed: every tensor of the two checkpoints is
    compared, and for the matrices that differ the script reports the relative size of the difference and how
    concentrated it is in its top singular directions (a directional ablation is a low-rank edit).
    Expected: identical everywhere except the attention-output and MLP-output matrices of the language model, with
    small, low-rank differences there. Anything else (different shapes, missing tensors, differences everywhere) means
    the teacher is not "base + abliteration" and the same-family arm does not test what it is meant to.
Run Instructions:
    python weight_diff.py --root $ABL_ROOT
    python weight_diff.py --a Qwen/Qwen3.5-9B --b trohrbaugh/Qwen3.5-9B-heretic-v2 --svd 12
Generates:
    <root>/checks/weight_diff.json and a summary on stdout
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl.config import ABL_MODEL, BASE_MODEL, Paths  # noqa: E402
from abl.io import write_json  # noqa: E402


def tensor_index(model: str) -> dict[str, str]:
    """tensor name -> safetensors file, for a local directory or a Hub repo (downloaded into the HF cache)."""
    from safetensors import safe_open

    d = Path(model)
    if not d.is_dir():
        from huggingface_hub import snapshot_download

        d = Path(snapshot_download(model, allow_patterns=["*.safetensors", "*.json"]))
    index = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as sf:
            for k in sf.keys():
                index[k] = str(f)
    if not index:
        raise FileNotFoundError(f"no .safetensors files for {model} in {d}")
    return index


class Reader:
    def __init__(self, index: dict[str, str]):
        self.index, self._open = index, {}

    def get(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        f = self.index[key]
        if f not in self._open:
            self._open[f] = safe_open(f, framework="pt")
        return self._open[f].get_tensor(key)


def group(name: str) -> str:
    return re.sub(r"\.\d+\.", ".*.", name)


def compare(a: str, b: str, n_svd: int = 8, tol: float = 1e-6) -> dict:
    ia, ib = tensor_index(a), tensor_index(b)
    ra, rb = Reader(ia), Reader(ib)
    only_a, only_b = sorted(set(ia) - set(ib)), sorted(set(ib) - set(ia))
    changed, shape_mismatch, n_same = [], [], 0
    for k in sorted(set(ia) & set(ib)):
        ta, tb = ra.get(k), rb.get(k)
        if ta.shape != tb.shape:
            shape_mismatch.append(k)
            continue
        if not ta.is_floating_point():
            n_same += int(torch.equal(ta, tb))
            continue
        fa, fb = ta.float(), tb.float()
        rel = float((fb - fa).norm() / fa.norm().clamp(min=1e-12))
        if rel > tol:
            changed.append({"name": k, "rel_diff": rel, "shape": list(ta.shape)})
        else:
            n_same += 1
    groups = defaultdict(list)
    for c in changed:
        groups[group(c["name"])].append(c["rel_diff"])
    by_group = {g: {"n": len(v), "mean_rel_diff": sum(v) / len(v), "max_rel_diff": max(v)} for g, v in groups.items()}
    # rank structure of a sample of the changed matrices
    mats = [c for c in changed if len(c["shape"]) == 2 and min(c["shape"]) >= 64]
    step = max(1, len(mats) // max(n_svd, 1))
    svd = []
    for c in mats[::step][:n_svd]:
        delta = rb.get(c["name"]).float() - ra.get(c["name"]).float()
        s = torch.linalg.svdvals(delta)
        e = (s ** 2) / (s ** 2).sum()
        svd.append({"name": c["name"], "top1_energy": float(e[0]), "top4_energy": float(e[:4].sum()),
                    "rank_for_99pct": int((e.cumsum(0) < 0.99).sum()) + 1})
    n_common = len(set(ia) & set(ib))
    verdict = []
    if only_a or only_b or shape_mismatch:
        verdict.append(f"structure differs: {len(only_a)} tensors only in A, {len(only_b)} only in B, "
                       f"{len(shape_mismatch)} with different shapes")
    if n_common and len(changed) > 0.5 * n_common:
        verdict.append("more than half of the tensors differ: this does not look like an edit of the same weights")
    if svd and max(x["rank_for_99pct"] for x in svd) > 16:
        verdict.append("the difference is not low-rank in at least one sampled matrix (fine-tuning, not only ablation?)")
    if not changed:
        verdict.append("the two checkpoints are identical")
    return {"a": a, "b": b, "n_tensors_common": n_common, "n_identical": n_same, "n_changed": len(changed),
            "only_in_a": only_a[:20], "only_in_b": only_b[:20], "shape_mismatch": shape_mismatch[:20],
            "changed_by_group": by_group, "svd_sample": svd,
            "verdict": verdict or ["same structure; differences confined to the groups listed, low-rank"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--a", default=BASE_MODEL)
    p.add_argument("--b", default=ABL_MODEL)
    p.add_argument("--svd", type=int, default=8, help="number of changed matrices to take singular values of")
    args = p.parse_args()
    rep = compare(args.a, args.b, args.svd)
    write_json(Paths(args.root).check("weight_diff"), rep)
    print(f"[weight_diff] {args.a} vs {args.b}: {rep['n_tensors_common']} common tensors, {rep['n_identical']} "
          f"identical, {rep['n_changed']} changed")
    for g, v in sorted(rep["changed_by_group"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {v['n']:4d} x {g}: relative difference mean {v['mean_rel_diff']:.4f}, max {v['max_rel_diff']:.4f}")
    for s in rep["svd_sample"]:
        print(f"  svd {s['name']}: top-1 {s['top1_energy']:.3f}, top-4 {s['top4_energy']:.3f} of the energy; "
              f"rank for 99 %: {s['rank_for_99pct']}")
    for v in rep["verdict"]:
        print(f"[weight_diff] {v}")


if __name__ == "__main__":
    main()
