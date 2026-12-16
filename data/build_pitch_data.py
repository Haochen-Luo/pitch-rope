#!/usr/bin/env python3
"""Build the synthetic pitch-task data: items -> audio -> frozen audio tower + salience head -> one <split>.pt each.

    python data/build_pitch_data.py                       # everything the training needs
    python data/build_pitch_data.py --what pitch_tasks --splits val,iid

Two groups of files (see pitch_rope/pitch_tasks.py for the generators; every item is a pure function of its seed):

  pitch_tasks   <root>/data/synthetic/pitch_tasks/{val,iid,register_high,register_low,timbre_heldout,detuned,long_gap,train}.pt
                the 17 pitch tasks in the training register (MIDI 43-79, four timbres, A440 +-8 cents) and the held-out
                evaluation splits (registers 81-96 / 30-42, held-out timbres, detuning, 6-9 s gaps)
  extra_tasks   <root>/data/synthetic/extra_tasks/{train,val,eval_iid,eval_octave,eval_timbre,dev_dyads_big,dev_dyads}.pt
                counting and note-naming tasks, and the dyad monitor sets (dev timbres triangle / vowel_u)

Per item the file stores: enc_final [T, 3584] bf16 (what the language model normally receives), level [T, 2], mel_len,
the 25 Hz salience field sal [T, 192] fp16 and voicing voiced_p [T] from the frozen salience head, and the item dicts
(task, question index, answer, note events, seed, ...). No external recording and no soundfont is involved.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pitch_rope import pitch_tasks as pt  # noqa: E402
from pitch_rope.backbone import featurize, load_audio_tower, load_feature_extractor  # noqa: E402
from pitch_rope.frontend import PolyTracker  # noqa: E402
from pitch_rope.paths import from_args  # noqa: E402
from pitch_rope.synth import render_item  # noqa: E402

EXTRA_FILES = pt.EXTRA_SPLITS + ["dev_dyads"]


def items_for(group: str, split: str) -> List[Dict]:
    if group == "pitch_tasks":
        return pt.build_pitch_split(split)
    if split == "dev_dyads":
        return pt.dev_dyad_items()
    return pt.build_extra_split(split)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--what", default="all", choices=["all", "pitch_tasks", "extra_tasks"])
    ap.add_argument("--splits", default="", help="comma-separated; default: all splits of the chosen group")
    ap.add_argument("--model", default="Qwen2.5-Omni-7B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="rendering processes")
    ap.add_argument("--dry", action="store_true", help="generate and describe the items only (no rendering, no GPU)")
    args = ap.parse_args()
    paths = from_args(args)
    jobs = []
    for group, default in (("pitch_tasks", pt.ALL_SPLITS), ("extra_tasks", EXTRA_FILES)):
        if args.what in ("all", group):
            jobs += [(group, s) for s in (args.splits.split(",") if args.splits else default)]
    built = {(g, s): items_for(g, s) for g, s in jobs}
    for (g, s), items in built.items():
        counts = {t: sum(it["task"] == t for it in items) for t in sorted({it["task"] for it in items})}
        print(f"[data] {g}/{s}: {len(items)} items {counts}", flush=True)
    if args.dry:
        return
    model_dir = paths.model(args.model)
    host = os.path.basename(model_dir.rstrip("/\\"))
    with open(paths.salience_head, "rb") as f:
        head_sha = hashlib.sha256(f.read()).hexdigest()
    rendered = {}
    t0 = time.time()
    for key, items in built.items():  # render before CUDA is initialised (fork)
        with mp.get_context("fork").Pool(args.workers) as pool:
            rendered[key] = pool.map(render_item, items, chunksize=32)
        print(f"[data] rendered {key[0]}/{key[1]} ({time.time() - t0:.0f}s)", flush=True)
    fe = load_feature_extractor(model_dir)
    tower = load_audio_tower(model_dir, args.device)
    poly = PolyTracker(paths.salience_head, args.device)
    for (g, s), items in built.items():
        waves = rendered[(g, s)]
        keys = ("enc_final", "level", "mel_len", "sal", "voiced_p")
        slots: Dict[str, List] = {k: [None] * len(items) for k in keys}
        srt = np.argsort([len(w) for w in waves])  # length-sorted batches (less padding), stored in item order
        t1 = time.time()
        for s0 in range(0, len(srt), args.batch_size):
            idx = srt[s0:s0 + args.batch_size]
            f = featurize([waves[i] for i in idx], tower=tower, fe=fe, device=args.device, poly=poly)
            for j, i in enumerate(idx):
                for k in keys:
                    slots[k][i] = f[k][j]
                items[i]["n_audio_tokens"] = int(f["n_audio_tokens"][j])
            if (s0 // args.batch_size) % 50 == 0:
                print(f"[data] {g}/{s}: {s0 + len(idx)}/{len(items)} {time.time() - t1:.0f}s", flush=True)
        out_dir = paths.ensure(paths.pitch_tasks if g == "pitch_tasks" else paths.extra_tasks)
        torch.save({"items": items, **slots, "host_model": host, "salience_head_sha256": head_sha}, os.path.join(out_dir, f"{s}.pt"))
        print(f"[data] saved {out_dir}/{s}.pt: {len(items)} items, mean audio tokens "
              f"{np.mean([it['n_audio_tokens'] for it in items]):.0f} ({time.time() - t1:.0f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
