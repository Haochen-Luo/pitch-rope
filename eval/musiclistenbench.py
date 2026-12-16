#!/usr/bin/env python3
"""Zero-shot MusicListenBench evaluation of a run (or the base model); nothing here was seen in training.

    python eval/musiclistenbench.py --run RUN            # a run below <root>/runs
    python eval/musiclistenbench.py                      # the base model

Protocol (as for open models in the benchmark): the answer is whichever of the tokens 'A' / 'B' has the larger logit at
the first answer position. Reported per task (Q1 melody, Q2 harmony, Q3 timbre, Q4 rhythm):
  clean accuracy; MR (miss rate: FLIP items answered wrongly); FFR (false-flip rate: STAY items answered wrongly), also
  per STAY factor (echo / eq / hiss / transposition); AccFS = 1 - (MR + FFR) / 2; FFRc = P(STAY wrong | clean item right).
Sets: rendered/test, rendered/test_flip_stay, real/test, real/test_flip_stay.
Output: <root>/eval/<run or base>/musiclistenbench/{summary.json, pred_<subset>_<split>.jsonl}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pitch_rope.paths import from_args  # noqa: E402
from pitch_rope.runtime import load_run  # noqa: E402
from pitch_rope.synth import SR  # noqa: E402

BENCHMARK = "MusicListenBench"
DEFAULT_SETS = "rendered/test,rendered/test_flip_stay,real/test,real/test_flip_stay"


def load_items(data_root: str, subset: str, split: str) -> List[Dict]:
    folder = os.path.join(data_root, subset, split)
    items = [json.loads(l) for l in open(os.path.join(folder, "metadata.jsonl"), encoding="utf-8")]
    meta_file = os.path.join(data_root, subset, "items", "eval_perturb.meta.jsonl" if "flip" in split else "eval.meta.jsonl")
    meta = {}
    if os.path.exists(meta_file):
        for l in open(meta_file, encoding="utf-8"):
            m = json.loads(l)
            meta[m["voice"]] = m
    for it in items:
        it["path"] = os.path.join(folder, it["file_name"])
        # file names: <task>__<split>__<level>__<idx>__base.wav  or  ...__<idx>__<flip|stay>__<factor>.wav
        parts = os.path.splitext(os.path.basename(it["file_name"]))[0].split("__")
        if parts[-1] == "base":
            it["kind"], it["factor"], it["base_item"] = "base", None, "__".join(parts[:-1])
        else:
            it["kind"], it["factor"], it["base_item"] = parts[-2], parts[-1], "__".join(parts[:-2])
        m = meta.get(it["file_name"], {})
        if m and m.get("kind") not in (None, it["kind"]):
            raise RuntimeError(f"kind mismatch for {it['file_name']}: {m.get('kind')} vs {it['kind']}")
        it["level"] = m.get("level")
    return items


def summarize(recs: List[Dict]) -> Dict:
    res: Dict = {}
    by_task = defaultdict(list)
    for r in recs:
        by_task[r["task"]].append(r)
    for task, rs in sorted(by_task.items()):
        cell: Dict = {}
        base = [r for r in rs if r["kind"] == "base"]
        flip = [r for r in rs if r["kind"] == "flip"]
        stay = [r for r in rs if r["kind"] == "stay"]
        if base:
            cell["clean_acc"] = round(float(np.mean([r["correct"] for r in base])), 4)
            cell["n_clean"] = len(base)
        if flip or stay:
            mr = float(np.mean([not r["correct"] for r in flip])) if flip else float("nan")
            ffr = float(np.mean([not r["correct"] for r in stay])) if stay else float("nan")
            cell.update(MR=round(mr, 4), FFR=round(ffr, 4), AccFS=round(1 - (mr + ffr) / 2, 4), n_flip=len(flip), n_stay=len(stay))
            for fac in sorted({r["factor"] for r in stay if r["factor"]}):
                sub = [r for r in stay if r["factor"] == fac]
                cell[f"FFR_{fac}"] = round(float(np.mean([not r["correct"] for r in sub])), 4)
                cell[f"n_{fac}"] = len(sub)
        res[task] = cell
    return res


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="repository data root (default: env PITCH_ROPE_ROOT)")
    p.add_argument("--run", default=None, help="run name below <root>/runs; omit for the base model")
    p.add_argument("--data-dir", default=None, help="MusicListenBench data folder (default: <root>/data/benchmarks/MusicListenBench/data)")
    p.add_argument("--sets", default=DEFAULT_SETS)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="first N items per set (0 = all)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    import librosa

    paths = from_args(args)
    data_root = args.data_dir or os.path.join(paths.benchmark(BENCHMARK), "data")
    rt = load_run(paths, args.run, args.device)
    out_dir = paths.ensure(os.path.join(paths.eval_out(args.run or "base"), "musiclistenbench"))
    summary = {"run": args.run or "base", "sets": {}}
    for s in args.sets.split(","):
        subset, split = s.split("/")
        items = load_items(data_root, subset, split)
        if args.limit:
            items = items[: args.limit]
        t0 = time.time()
        recs = []
        for start in range(0, len(items), args.bs):
            chunk = items[start:start + args.bs]
            waves = [librosa.load(it["path"], sr=SR, mono=True)[0].astype(np.float32) for it in chunk]
            preds, margins = rt.choose_ab(waves, [it["question"] for it in chunk])
            for it, pred, margin in zip(chunk, preds, margins):
                recs.append(dict(item_id=it["item_id"], task=it["task"], kind=it["kind"], factor=it["factor"],
                                 level=it["level"], base_item=it["base_item"], answer=it["answer"], pred=pred,
                                 correct=pred == it["answer"], margin=float(margin)))
        summary["sets"][s] = summarize(recs)
        with open(os.path.join(out_dir, f"pred_{subset}_{split}.jsonl"), "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        print(json.dumps({"set": s, "sec": round(time.time() - t0), **summary["sets"][s]}), flush=True)
    # FFRc: STAY wrong given the clean base item was right (same subset)
    for subset in ("rendered", "real"):
        cp = os.path.join(out_dir, f"pred_{subset}_test.jsonl")
        fp = os.path.join(out_dir, f"pred_{subset}_test_flip_stay.jsonl")
        if os.path.exists(cp) and os.path.exists(fp):
            clean = {json.loads(l)["base_item"]: json.loads(l)["correct"] for l in open(cp)}
            stays = [json.loads(l) for l in open(fp)]
            stays = [r for r in stays if r["kind"] == "stay" and clean.get(r["base_item"])]
            by = defaultdict(list)
            for r in stays:
                by[r["task"]].append(not r["correct"])
                by[f"{r['task']}:{r['factor']}"].append(not r["correct"])
            summary.setdefault("FFRc", {})[subset] = {k: round(float(np.mean(v)), 4) for k, v in sorted(by.items())}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({"FFRc": summary.get("FFRc")}), flush=True)


if __name__ == "__main__":
    main()
