#!/usr/bin/env python3
"""NSynth zero-shot test: the pitch tasks rendered from real recordings of 34 instruments never seen anywhere.

    python eval/nsynth_zeroshot.py check                 # CPU: pitch check of the candidate notes
    python eval/nsynth_zeroshot.py build                 # render + featurise (GPU) -> <root>/data/nsynth/zeroshot/zs.pt
    python eval/nsynth_zeroshot.py score --run RUN       # accuracy per task with the in-house scorer
    python eval/nsynth_zeroshot.py score                 # the base model (no adapter, audio tokens passed unchanged)

Data: the instruments of nsynth-valid, 120 items per task (seed 20261215), the twelve pitch tasks of training, every
note taken from a real NSynth recording inside MIDI 43-79. A note is used only when NSynth does not tag it multiphonic
or tempo-synced, an independent pitch estimate (YIN) is within 50 cents of the labelled pitch, and it is not nearly
silent. An instrument is used when it has at least 20 consecutive usable semitones inside MIDI 43-79. nsynth-valid has
few notes per instrument and velocity, so a clip may mix velocities; every note is then scaled to the same peak.

Score: per-task accuracy (``pitch_rope.prompts.evaluate``, the scorer used during training), per instrument family, and
for the two comparison tasks the "same" items split by whether the second clip is transposed. ``mean_rel8`` is the mean
over the eight relational tasks interval, contour, same_diff, transpose, chord_quality, dyad_simul, chord_count,
prog_same. Output: <root>/eval/<run or base>/nsynth_zeroshot.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pitch_rope import pitch_tasks as pt  # noqa: E402
from pitch_rope.paths import from_args  # noqa: E402
from pitch_rope.synth import SR  # noqa: E402

LO, HI = 43, 79
MIN_RUN = 20
BAD_QUAL = ("multiphonic", "tempo-synced")
SOURCES = ("acoustic", "electronic")
TAIL = 0.15
BASE_TASKS = ("interval", "contour", "same_diff", "transpose")
CHORD_TASKS = ("chord_quality", "dyad_simul", "chord_count", "prog_same")
TASKS = ("same_diff", "transpose", "prog_same", "interval", "contour", "chord_quality", "dyad_simul", "chord_count",
         "seq_count", "note_pitch", "seq_pitches", "chord_pitches")  # order fixes the random stream
N_ITEMS = 120
SEED = 20261215
REL8 = ["interval", "contour", "same_diff", "transpose", "chord_quality", "dyad_simul", "chord_count", "prog_same"]

NS_DIR = ""  # nsynth-valid directory, set in main() before any worker process is forked
VMAP: Dict[str, Dict[int, List[int]]] = {}  # instrument -> pitch -> available velocities


def _candidates() -> Dict[str, Dict]:
    meta = json.load(open(os.path.join(NS_DIR, "examples.json")))
    return {k: v for k, v in meta.items() if v["instrument_source_str"] in SOURCES and LO <= v["pitch"] <= HI
            and not any(q in BAD_QUAL for q in v["qualities_str"])}


def _check_one(a: Tuple[str, str, int]):
    key, path, pitch = a
    import librosa
    import soundfile as sf

    try:
        y, sr = sf.read(path, dtype="float32")
        assert sr == SR and y.ndim == 1
        seg = y[800:800 + 24000]
        f = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
        f0 = librosa.yin(seg, fmin=f / 1.9, fmax=f * 2.2, sr=sr, frame_length=2048, hop_length=256)
        rms = librosa.feature.rms(y=seg, frame_length=2048, hop_length=256)[0]
        m = min(len(f0), len(rms))
        keep = rms[:m] > 0.1 * rms[:m].max()
        level = float(np.sqrt(np.mean(y[:4800] ** 2)))
        if keep.sum() < 5:
            return key, [False, None, round(level, 5)]
        cents = float(1200.0 * np.log2(np.median(f0[:m][keep]) / f))
        return key, [bool(abs(cents) <= 50.0 and level >= 0.003), round(cents, 1), round(level, 5)]
    except Exception as e:  # noqa: BLE001
        return key, [False, None, 0.0, type(e).__name__]


def check(out_dir: str, workers: int) -> None:
    cand = _candidates()
    jobs = [(k, os.path.join(NS_DIR, "audio", f"{k}.wav"), v["pitch"]) for k, v in cand.items()]
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        res = dict(pool.imap_unordered(_check_one, jobs, chunksize=64))
    json.dump(res, open(os.path.join(out_dir, "pitch_check_zs.json"), "w"))
    ok = sum(1 for v in res.values() if v[0])
    by_fam: Dict[str, List[int]] = {}
    for k, v in res.items():
        c = by_fam.setdefault(cand[k]["instrument_source_str"] + "/" + cand[k]["instrument_family_str"], [0, 0])
        c[0] += 1
        c[1] += int(v[0])
    print(f"[nsynth check] {len(res)} candidate notes, {ok} pass ({100 * ok / max(1, len(res)):.1f}%), {time.time() - t0:.0f}s", flush=True)
    for f, (n, k) in sorted(by_fam.items()):
        print(f"   {f:24s} {k:6d} / {n:6d}  {100 * k / n:.1f}%", flush=True)


def load_index(out_dir: str):
    """instrument -> [(velocity, lo, hi)]: the longest run of consecutive usable pitches inside LO..HI, if >= MIN_RUN."""
    cand = _candidates()
    chk = json.load(open(os.path.join(out_dir, "pitch_check_zs.json")))
    ok: Dict[Tuple[str, int], set] = {}
    fam: Dict[str, str] = {}
    for k, v in cand.items():
        if not chk.get(k, [False])[0]:
            continue
        # any velocity: key velocity 0, the velocities per pitch are kept in VMAP
        ok.setdefault((v["instrument_str"], 0), set()).add(v["pitch"])
        VMAP.setdefault(v["instrument_str"], {}).setdefault(v["pitch"], []).append(int(v["velocity"]))
        fam[v["instrument_str"]] = v["instrument_family_str"]
    ranges: Dict[str, List[Tuple[int, int, int]]] = {}
    for (inst, vel), ps in sorted(ok.items()):
        best, a = None, None
        for m in range(LO, HI + 2):
            if m in ps and a is None:
                a = m
            if m not in ps and a is not None:
                if best is None or (m - a) > (best[1] - best[0] + 1):
                    best = (a, m - 1)
                a = None
        if best and best[1] - best[0] + 1 >= MIN_RUN:
            ranges.setdefault(inst, []).append((int(vel), best[0], best[1]))
    return ranges, fam, ok


def build_items(out_dir: str) -> List[Dict]:
    ranges, fam, ok = load_index(out_dir)
    insts = sorted(ranges)
    rng = np.random.default_rng(SEED)
    items = []
    for task in TASKS:
        for _ in range(N_ITEMS):
            for _try in range(100):
                inst = insts[int(rng.integers(len(insts)))]
                vel, lo, hi = ranges[inst][int(rng.integers(len(ranges[inst])))]
                cfg = dict(notes=(lo, hi), timbres=["ns"], detune=False)
                try:
                    if task in BASE_TASKS:
                        it = pt.make_item(task, cfg, rng)
                    elif task in CHORD_TASKS:
                        it = pt.make_chord_item(task, cfg, rng)
                    else:
                        it = pt.make_extra_item(task, (lo, hi), ["ns"], rng)
                except RuntimeError:
                    continue
                if all(int(ev[2]) in ok[(inst, vel)] for ev in it["events"]):
                    break
            else:
                raise RuntimeError(f"could not build a {task} item")
            it["timbre"] = "ns_" + fam[inst]
            # one preferred velocity (covers most of the clip's pitches), the nearest available one elsewhere
            ps = sorted({int(ev[2]) for ev in it["events"]})
            pref = max(sorted({v for q in ps for v in VMAP[inst][q]}), key=lambda v: sum(v in VMAP[inst][q] for q in ps))
            it["ns"] = dict(part="nsynth-valid", inst=inst, vel=None,
                            vel_by_pitch={str(q): min(VMAP[inst][q], key=lambda v: abs(v - pref)) for q in ps})
            items.append(it)
    items = [items[i] for i in rng.permutation(len(items))]
    for k, it in enumerate(items):
        it["split"], it["idx"] = "ns_zs", k
    fams: Dict[str, int] = {}
    for it in items:
        fams[it["timbre"]] = fams.get(it["timbre"], 0) + 1
    print(f"[nsynth data] {len(insts)} instruments usable, {len({it['ns']['inst'] for it in items})} used; "
          f"items by family {dict(sorted(fams.items()))}", flush=True)
    return items


def render_item(it: Dict) -> np.ndarray:
    import soundfile as sf

    rng = np.random.default_rng(it["seed"])
    ns = it["ns"]
    end = max(ev[0] + ev[1] for ev in it["events"]) + TAIL
    wave = np.zeros(int(round(end * SR)), dtype=np.float64)
    for ev in it["events"]:
        s, d, m = ev[:3]
        vel = ns["vel"] if ns.get("vel") is not None else ns["vel_by_pitch"][str(int(m))]
        y, sr = sf.read(os.path.join(NS_DIR, "audio", f"{ns['inst']}-{int(m):03d}-{vel:03d}.wav"), dtype="float32")
        assert sr == SR
        a, n = int(round(s * SR)), int(round((d - 0.02) * SR))
        r = 2.0 ** ((it["cents"] + rng.uniform(-3, 3)) / 1200.0)  # same small detuning as the synthetic items, by resampling
        seg = np.interp(np.arange(n) * r, np.arange(len(y)), y)
        if ns.get("vel") is None:  # mixed velocities: equal note peaks
            seg = seg / max(float(np.abs(seg).max()), 1e-4)
        f = min(n, int(0.03 * SR))
        seg[n - f:] *= np.linspace(1.0, 0.0, f)
        k = min(n, 32)
        seg[:k] *= np.linspace(0.0, 1.0, k)
        wave[a:a + n] += seg
    peak = float(np.abs(wave).max())
    return (wave * (float(rng.uniform(0.3, 0.9)) / max(peak, 1e-4))).astype(np.float32)


def cmd_build(args, paths, out_dir: str) -> None:
    import torch

    from pitch_rope.backbone import featurize, load_audio_tower, load_feature_extractor
    from pitch_rope.frontend import PolyTracker

    items = build_items(out_dir)
    counts = {t: sum(it["task"] == t for it in items) for t in sorted({it["task"] for it in items})}
    print(f"[nsynth data] {len(items)} items {counts}", flush=True)
    if args.dry:
        return
    model_dir = paths.model(args.model)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:  # render before CUDA is initialised
        waves = pool.map(render_item, items, chunksize=32)
    fe = load_feature_extractor(model_dir)
    tower = load_audio_tower(model_dir, args.device)
    poly = PolyTracker(paths.salience_head, args.device)
    keys = ("enc_final", "level", "mel_len", "sal", "voiced_p")
    slots: Dict[str, List] = {k: [None] * len(items) for k in keys}
    srt = np.argsort([len(w) for w in waves])
    for s0 in range(0, len(srt), args.batch_size):
        idx = srt[s0:s0 + args.batch_size]
        f = featurize([waves[i] for i in idx], fe, tower, args.device, poly=poly)
        for j, i in enumerate(idx):
            for k in keys:
                slots[k][i] = f[k][j]
            items[i]["n_audio_tokens"] = int(f["n_audio_tokens"][j])
        if (s0 // args.batch_size) % 25 == 0:
            print(f"[nsynth data] {s0 + len(idx)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    with open(paths.salience_head, "rb") as fh:
        head_sha = hashlib.sha256(fh.read()).hexdigest()
    torch.save({"items": items, **slots, "host_model": os.path.basename(model_dir.rstrip("/\\")),
                "salience_head_sha256": head_sha}, os.path.join(out_dir, "zs.pt"))
    if args.save_wavs:  # a few rendered items for listening
        import soundfile as sf

        listen = paths.ensure(os.path.join(out_dir, "listen"))
        for i in range(min(args.save_wavs, len(items))):
            sf.write(os.path.join(listen, f"zs_{i:03d}_{items[i]['task']}_{items[i]['ns']['inst']}_{items[i]['answer'].replace(' ', '_')[:20]}.wav"),
                     waves[i], SR)
    print(f"[nsynth data] saved {os.path.join(out_dir, 'zs.pt')}: {len(items)} items, mean audio tokens "
          f"{np.mean([it['n_audio_tokens'] for it in items]):.0f} ({time.time() - t0:.0f}s)", flush=True)


def cmd_score(args, paths, out_dir: str) -> None:
    from pitch_rope.prompts import Split, evaluate
    from pitch_rope.runtime import load_run

    rt = load_run(paths, args.run, args.device)
    split = Split(args.file or os.path.join(out_dir, "zs.pt"))
    r = evaluate(rt.model, rt.fusion, rt.pb, split, args.device, bs=args.bs)
    recs, items = r["records"], split.items
    assert len(recs) == len(items) and all(a["task"] == b["task"] and a["answer"] == b["answer"] for a, b in zip(recs, items))
    acc = lambda rs: round(float(np.mean([x["correct"] for x in rs])), 4) if rs else None  # noqa: E731
    out = {"run": args.run or "base", "n": len(recs), "tasks": {}, "families": {}, "pairs": {}}
    for t in sorted({x["task"] for x in recs}):
        rs = [x for x in recs if x["task"] == t]
        out["tasks"][t] = {"n": len(rs), "acc": acc(rs)}
        if t in ("same_diff", "prog_same"):
            out["tasks"][t].update(acc_A=acc([x for x in rs if x["answer"] == "A"]), acc_B=acc([x for x in rs if x["answer"] == "B"]))
    for f in sorted({x["timbre"] for x in recs}):
        out["families"][f] = {"n": sum(x["timbre"] == f for x in recs), "acc": acc([x for x in recs if x["timbre"] == f])}
    for t in ("same_diff", "prog_same"):
        same = [(x, it) for x, it in zip(recs, items) if x["task"] == t and x["answer"] == "A"]
        diff = [x for x in recs if x["task"] == t and x["answer"] == "B"]
        out["pairs"][t] = {"same_not_transposed": acc([x for x, it in same if it["info"]["shift"] == 0]),
                           "n_same_not_transposed": sum(it["info"]["shift"] == 0 for _, it in same),
                           "same_transposed": acc([x for x, it in same if it["info"]["shift"] != 0]),
                           "n_same_transposed": sum(it["info"]["shift"] != 0 for _, it in same),
                           "different": acc(diff), "n_different": len(diff)}
    out["mean_rel8"] = round(float(np.mean([out["tasks"][t]["acc"] for t in REL8])), 4)
    out["mean_naming3"] = round(float(np.mean([out["tasks"][t]["acc"] for t in ("note_pitch", "seq_pitches", "chord_pitches")])), 4)
    dst = paths.ensure(paths.eval_out(args.run or "base"))
    json.dump(out, open(os.path.join(dst, "nsynth_zeroshot.json"), "w"), indent=1)
    print(json.dumps(out), flush=True)


def main() -> None:
    global NS_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--root", default=None, help="repository data root (default: env PITCH_ROPE_ROOT)")
        p.add_argument("--workers", type=int, default=os.cpu_count() or 1)

    p = sub.add_parser("check", help="pitch check of the candidate notes (CPU)")
    common(p)
    p = sub.add_parser("build", help="render and featurise the zero-shot items")
    common(p)
    p.add_argument("--model", default="Qwen2.5-Omni-7B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dry", action="store_true", help="build and describe the items only (no rendering, no GPU)")
    p.add_argument("--save-wavs", type=int, default=24, help="rendered items written to <zeroshot dir>/listen")
    p = sub.add_parser("score", help="score a run (or the base model) on the zero-shot items")
    common(p)
    p.add_argument("--run", default=None, help="run name below <root>/runs; omit for the base model")
    p.add_argument("--file", default=None, help="default: <root>/data/nsynth/zeroshot/zs.pt")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--device", default="cuda")
    args = ap.parse_args()
    paths = from_args(args)
    NS_DIR = paths.nsynth_valid
    out_dir = paths.ensure(paths.nsynth_zeroshot)
    {"check": lambda a, p, o: check(o, a.workers), "build": cmd_build, "score": cmd_score}[args.cmd](args, paths, out_dir)


if __name__ == "__main__":
    main()
