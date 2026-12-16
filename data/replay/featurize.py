#!/usr/bin/env python3
"""Replay features for train.py: the audio tower and salience-head features of every replay input.

    python data/replay/featurize.py [--only train,dev]

Reads the base-model targets (<root>/data/replay/targets/*.jsonl, make_targets.py), drops answers that hit the
generation cap, and featurises every audio input exactly as the pitch data (build_pitch_data.py): frozen audio tower
output enc_final [T, 3584] bf16, level [T, 2], mel_len, the 25 Hz salience field sal [T, 192] fp16 and voicing voiced_p
[T]; text-only items carry no tensors (None).
Writes <root>/data/replay/features/train.pt and dev.pt: {items, enc_final, level, mel_len, sal, voiced_p (one entry per
item), host_model, salience_head_sha256}; train.py checks the last two against its host model and salience head.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from pitch_rope.backbone import featurize, load_audio_tower, load_feature_extractor  # noqa: E402
from pitch_rope.frontend import PolyTracker  # noqa: E402
from pitch_rope.paths import from_args  # noqa: E402

KEEP = ("id", "cat", "split", "kind", "lang", "prompt", "target_ids", "kl", "ref", "question", "err", "target_from")
KEYS = ("enc_final", "level", "mel_len", "sal", "voiced_p")


def featurize_all(waves, fe, tower, poly, bs: int, device: str) -> dict:
    slots = {k: [None] * len(waves) for k in KEYS + ("n_audio_tokens",)}
    srt = np.argsort([len(w) for w in waves])  # length-sorted batches (less padding), stored in item order
    t0 = time.time()
    for s0 in range(0, len(srt), bs):
        idx = srt[s0:s0 + bs]
        f = featurize([waves[i] for i in idx], fe, tower, device, poly=poly)
        for j, i in enumerate(idx):
            for k in slots:
                slots[k][i] = f[k][j]
        if (s0 // bs) % 50 == 0:
            print(f"[featurize] {s0 + len(idx)}/{len(waves)} {time.time() - t0:.0f}s", flush=True)
    return slots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--model", default="Qwen2.5-Omni-7B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--only", default="train,dev")
    args = ap.parse_args()
    import librosa

    paths = from_args(args)
    model_dir = paths.model(args.model)
    host = os.path.basename(model_dir.rstrip("/\\"))
    with open(paths.salience_head, "rb") as f:
        head_sha = hashlib.sha256(f.read()).hexdigest()
    out_dir = paths.ensure(paths.replay_features)
    fe = load_feature_extractor(model_dir)
    tower = load_audio_tower(model_dir, args.device)
    poly = PolyTracker(paths.salience_head, args.device)
    only = args.only.split(",")
    recs = []
    for f in sorted(glob.glob(os.path.join(paths.replay_targets, "*.jsonl"))):
        recs += [json.loads(x) for x in open(f, encoding="utf-8")]
    n_drop = sum(bool(r.get("drop")) for r in recs)
    recs = [r for r in recs if not r.get("drop")]
    print(f"[replay] {len(recs)} targets kept, {n_drop} dropped (hit the cap)", flush=True)
    for split in ("train", "dev"):
        if split not in only:
            continue
        rs = [r for r in recs if r["split"] == split]
        items = [{k: r[k] for k in KEEP if k in r} for r in rs]
        tensors = {k: [None] * len(items) for k in KEYS}
        aud = [i for i, r in enumerate(rs) if r["kind"] == "audio"]
        waves = [librosa.load(os.path.join(paths.replay_raw, rs[i]["audio"]), sr=16000, mono=True)[0].astype(np.float32)
                 for i in aud]
        if aud:
            sl = featurize_all(waves, fe, tower, poly, args.bs, args.device)
            for j, i in enumerate(aud):
                for k in KEYS:
                    tensors[k][i] = sl[k][j]
                items[i]["n_audio_tokens"] = int(sl["n_audio_tokens"][j])
        torch.save({"items": items, **tensors, "host_model": host, "salience_head_sha256": head_sha},
                   os.path.join(out_dir, f"{split}.pt"))
        counts = {}
        for it in items:
            counts[it["cat"]] = counts.get(it["cat"], 0) + 1
        print(f"[replay] saved {split}: {len(items)} items {counts}; KL on {sum(bool(it['kl']) for it in items)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
