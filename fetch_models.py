#!/usr/bin/env python3
"""Download the three checkpoints into the current Hugging Face cache (HF_HOME). CPU, needs internet.

About:
    For putting the model cache on faster storage. Reading the weights from /project ran at about 15 MB/s, which made
    every cold model load take 20-30 minutes; the cache does not have to live under the output root. Download into the
    new location first, and only then point the jobs at it:
        HF_HOME=/work/<group>/<user>/abl_hf_cache bash slurm/submit.sh fetch
        # when that job has finished:
        echo 'export HF_HOME=/work/<group>/<user>/abl_hf_cache' >> .env
    Jobs started after the second line use the new cache; the first job's "[load] pre-read ... MB/s" line shows
    whether the new storage is faster.
Run Instructions:
    HF_HOME=/some/fast/dir python fetch_models.py
Generates:
    $HF_HOME/hub/models--*/
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl.config import ABL_MODEL, BASE_MODEL, CROSS_MODEL  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="ignored (the job scripts append it)")
    p.add_argument("--models", nargs="+", default=[BASE_MODEL, ABL_MODEL, CROSS_MODEL])
    args = p.parse_args()
    from huggingface_hub import snapshot_download

    print(f"[fetch] HF_HOME = {os.environ.get('HF_HOME', '(default ~/.cache/huggingface)')}", flush=True)
    failed = 0
    for repo in args.models:
        t0 = time.time()
        try:
            d = Path(snapshot_download(repo, token=os.environ.get("HF_TOKEN")))
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            print(f"[fetch] ok {repo}: {size / 1e9:.1f} GB in {time.time() - t0:.0f} s -> {d}", flush=True)
        except Exception as e:  # report every model before failing
            failed += 1
            print(f"[fetch] FAILED {repo}: {type(e).__name__}: {str(e)[:300]}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
