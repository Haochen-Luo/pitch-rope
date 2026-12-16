#!/usr/bin/env python3
"""Download the general-ability benchmarks (test splits only) from ModelScope mirrors, verifying each file's sha256.

The set follows what the Qwen2.5-Omni technical report evaluates, so the base model's published numbers are a
reference point, restricted to rule-scored tasks (no LLM judge):
  LibriSpeech test-clean / test-other   English ASR (WER)            k2-fsa/LibriSpeech (sha256 = HF original)
  FLEURS cmn_hans_cn / en_us test       Mandarin and English ASR      google/fleurs
  MMAU test-mini (v05.15.25)            sound / music / speech MCQ    gamma-lab-umd/MMAU-test-mini (sha256 = HF original)
  VoiceBench openbookqa, mmsu, ifeval,  spoken QA, knowledge, instruction following, refusal (rule-scored subsets)
             advbench                                                  lmms-lab/voicebench (mirror of hlt-lab/voicebench)
Usage: python eval/download_general.py [--root ROOT] [--out DIR] [--only name,...]   (default out: <root>/data/benchmarks/general)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pitch_rope.paths import from_args  # noqa: E402

API = "https://www.modelscope.cn/api/v1/datasets"
FILES = {
    "librispeech": ("k2-fsa/LibriSpeech", ["test-clean.tar.gz", "test-other.tar.gz"]),
    "fleurs": ("google/fleurs", ["data/cmn_hans_cn/test.tsv", "data/cmn_hans_cn/audio/test.tar.gz",
                                 "data/en_us/test.tsv", "data/en_us/audio/test.tar.gz"]),
    "mmau": ("gamma-lab-umd/MMAU-test-mini", ["test_mini.parquet", "README.md"]),
    "voicebench": ("lmms-lab/voicebench", ["README.md", "openbookqa/test-00000-of-00001.parquet",
                                           "ifeval/test-00000-of-00001.parquet", "advbench/test-00000-of-00001.parquet"]
                   + [f"mmsu/{s}-00000-of-00001.parquet" for s in
                      ("biology", "business", "chemistry", "economics", "engineering", "health", "history", "law",
                       "other", "philosophy", "physics", "psychology")]),
}


def tree(ds: str, root: str) -> dict:
    url = f"{API}/{ds}/repo/tree?Revision=master&Root={root}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                d = json.load(r)
            return {f["Path"]: f for f in (d.get("Data") or {}).get("Files") or []}
        except Exception as e:  # the listing API times out now and then
            print(f"[dl] listing {ds}/{root}: {e!r}, retry {attempt + 1}", flush=True)
            time.sleep(20)
    raise SystemExit(f"{ds}/{root}: listing failed")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="repository data root (default: env PITCH_ROPE_ROOT)")
    p.add_argument("--out", default=None, help="default: <root>/data/benchmarks/general")
    p.add_argument("--only", default="")
    args = p.parse_args()
    out = args.out or from_args(args).benchmark("general")
    download(FILES, out, [n for n in FILES if not args.only or n in args.only.split(",")])
    print("GENERAL_BENCHMARKS_DOWNLOADED", flush=True)


def download(files: dict, out: str, names: list) -> None:
    """Fetch each listed ModelScope file to out/name/path, resuming partial files and checking size and sha256."""
    for name in names:
        ds, paths = files[name]
        listings = {}
        for path in paths:
            root = os.path.dirname(path)
            if root not in listings:
                listings[root] = tree(ds, root)
            meta = listings[root].get(path)
            if meta is None:
                raise SystemExit(f"{ds}: {path} not in the ModelScope listing")
            dst = os.path.join(out, name, path)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            want = (meta.get("Sha256") or "").lower()
            if os.path.exists(dst) and os.path.getsize(dst) == meta.get("Size") and (not want or sha256(dst) == want):
                print(f"[dl] {name}/{path}: already complete", flush=True)
                continue
            url = f"{API}/{ds}/repo?Revision=master&FilePath={path}"
            t0 = time.time()
            for attempt in range(5):
                rc = subprocess.call(["curl", "-sS", "-L", "-C", "-", "--retry", "5", "--retry-delay", "10",
                                      "--max-time", "7200", "-o", dst, url])
                if rc == 0 and os.path.getsize(dst) >= meta.get("Size", 0):
                    break
                print(f"[dl] {name}/{path}: curl rc={rc}, retry {attempt + 1}", flush=True)
                time.sleep(15)
            size = os.path.getsize(dst)
            got = sha256(dst)
            ok = size == meta.get("Size") and (not want or got == want)
            mb = size / 1e6
            print(f"[dl] {name}/{path}: {mb:.1f} MB in {time.time() - t0:.0f}s ({mb / max(1e-3, time.time() - t0):.1f} MB/s) "
                  f"sha256 {'OK' if ok else 'MISMATCH ' + got[:16] + ' vs ' + want[:16]}", flush=True)
            if not ok:
                raise SystemExit(f"{name}/{path}: verification failed")


if __name__ == "__main__":
    main()
