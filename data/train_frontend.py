#!/usr/bin/env python3
"""Train the frozen polyphonic salience head (the pitch front end).

Training clips (2 s each): sequences of note groups of 1-4 simultaneous distinct notes (0.15-0.8 s per group), in the
training register (MIDI 43-79) only. Two sources are mixed 1:1:
  * synthetic: the four training timbres (sine, saw, vowel_a, square) with optional decay / tremolo / vibrato envelopes;
  * real notes cut from NSynth-train (acoustic and electronic instruments, the `vocal` family removed), 70 % of the
    groups from a single instrument. A group is shortened to the shortest audible time of its notes, so decayed notes
    are never labelled as sounding. NSynth valid / test are never read.
Targets: Gaussian bumps (sigma 0.7 bins) at every sounding note, one independent sigmoid per pitch bin (BCE, positive
weight 5), plus an "any note" voicing. Augmentation: harmonic-channel masking of the HCQT.

    python data/train_frontend.py            # writes <root>/heads/salience_head.pt
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pitch_rope.frontend import BPO, HEAD_CONFIG, HOP, SR, TRAIN_MIDI, build  # noqa: E402
from pitch_rope.frontend import FLOOR  # noqa: E402
from pitch_rope.paths import from_args  # noqa: E402
from pitch_rope.synth import TRAIN_TIMBRES, render_note  # noqa: E402

N_NOTES_P = [0.3, 0.25, 0.25, 0.2]  # 1, 2, 3, 4 simultaneous notes
KEEP_S = 1.0  # seconds kept from each NSynth note onset (groups are at most 0.8 s)
_NOTES = None  # (audio int16 [N, KEEP_S*SR], dur [N], pitch [N], instrument [N]) for the forked workers
NS = None  # NSynth-train directory (set in main before the pools fork)


def synth_poly_clip(args: Tuple[int, Tuple[float, float], List[str], int, float], clip_s: float = 2.0):
    """Random sequence of note groups of 1..max_notes distinct notes (integer MIDI plus a shared +-8 cent offset per
    group, so chords stay in tune with each other). Returns (wave, active [T, 4] midi or nan, lab [T]):
    lab 1 = inside a group, 0 = silence, -1 = near a group edge (ignored)."""
    seed, (lo, hi), timbres, max_notes, env_p = args
    rng = np.random.default_rng(seed)
    n = int(clip_s * SR)
    wave = np.zeros(n)
    T = n // HOP + 1
    act = np.full((T, 4), np.nan, np.float32)
    lab = np.zeros(T, np.float32)
    centers = np.arange(T) * HOP / SR
    t = rng.uniform(0.0, 0.3)
    while t < clip_s - 0.15:
        d = min(rng.uniform(0.15, 0.8), clip_s - t - 0.02)
        k_notes = 1 if max_notes == 1 else int(rng.choice(4, p=N_NOTES_P)) + 1
        k_notes = min(k_notes, max_notes, int(hi - lo) + 1)
        notes = sorted(rng.choice(np.arange(int(math.ceil(lo)), int(math.floor(hi)) + 1), size=k_notes, replace=False))
        cents = rng.uniform(-8, 8) / 100.0
        mix_timbres = rng.random() < 0.3
        base_timbre = timbres[rng.integers(len(timbres))]
        # three draws that keep the random stream (and with it every clip) identical to the reported front end
        rng.uniform(0.3, 2.5), rng.uniform(-0.8, 0.8), rng.random(16)
        k = int(d * SR)
        tt = np.arange(k) / SR
        a = int(t * SR)
        for m in notes:
            timbre = timbres[rng.integers(len(timbres))] if mix_timbres else base_timbre
            amp = np.ones(k)
            curve = np.full(k, m + cents)
            if rng.random() < env_p:
                kind = rng.integers(3)
                if kind == 0:
                    amp = np.exp(-tt * rng.uniform(0.5, 30.0 * math.log(10) / 20.0 / max(d, 1e-3)))
                elif kind == 1:
                    amp = 1.0 - rng.uniform(0.1, 0.5) * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(3, 8) * tt))
                else:
                    curve = curve + rng.uniform(0.05, 0.2) * np.sin(2 * np.pi * rng.uniform(4, 7) * tt + rng.uniform(0, 2 * np.pi))
            tone = render_note(curve, timbre, rng)
            wave[a:a + k] += tone * amp * rng.uniform(0.5, 1.0)
        inner = (centers >= t + 0.02) & (centers <= t + d - 0.03)
        edge = (centers >= t - 0.02) & (centers <= t + d + 0.02) & ~inner
        for j, m in enumerate(notes):
            act[inner, j] = m + cents
        lab[inner] = 1.0
        lab[edge & (lab == 0)] = -1.0
        t += d + (rng.uniform(0.02, 0.35) if rng.random() < 0.5 else 0.0)
    wave *= rng.uniform(0.1, 0.9) / max(1e-6, np.abs(wave).max())
    if rng.random() < 0.5:
        wave += rng.normal(0, 10 ** (rng.uniform(-70, -45) / 20), n)
    return wave.astype(np.float32), act, lab


def _load_note(key: str):
    import soundfile as sf

    w, sr = sf.read(os.path.join(NS, "audio", key + ".wav"), dtype="float32")
    assert sr == SR, (key, sr)
    if w.ndim > 1:
        w = w.mean(1)
    fr = np.sqrt(np.mean(w[: len(w) // HOP * HOP].reshape(-1, HOP) ** 2, 1) + 1e-12)
    pk = int(np.argmax(fr))
    below = np.nonzero(fr[pk:] < fr[pk] * 10 ** (-30 / 20))[0]
    dur = (pk + (below[0] if len(below) else len(fr) - pk)) * HOP / SR
    keep = w[: int(KEEP_S * SR)]
    keep = np.pad(keep, (0, int(KEEP_S * SR) - len(keep)))
    m = np.abs(keep).max()
    return (keep / max(m, 1e-8) * 32767).astype(np.int16), min(dur, KEEP_S), m > 1e-4


def load_nsynth(sources, n_max: int, workers: int, seed: int = 0):
    meta = json.load(open(os.path.join(NS, "examples.json")))
    lo, hi = int(TRAIN_MIDI[0]), int(TRAIN_MIDI[1])
    keys = sorted(k for k, v in meta.items() if v["instrument_family_str"] != "vocal" and lo <= v["pitch"] <= hi
                  and v["instrument_source_str"] in sources)
    rng = np.random.default_rng(seed)
    if len(keys) > n_max:
        keys = sorted(rng.choice(keys, size=n_max, replace=False).tolist())
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(_load_note, keys, chunksize=64)
    ok = [i for i, o in enumerate(out) if o[2] and o[1] >= 0.1]
    audio = np.stack([out[i][0] for i in ok])
    dur = np.array([out[i][1] for i in ok], np.float32)
    pitch = np.array([meta[keys[i]]["pitch"] for i in ok], np.int32)
    inst = np.array([meta[keys[i]]["instrument"] for i in ok], np.int32)
    fam = {}
    for i in ok:
        f = meta[keys[i]]["instrument_family_str"]
        fam[f] = fam.get(f, 0) + 1
    assert "vocal" not in fam
    info = {"eligible": len(keys), "kept": len(ok), "instruments": int(len(set(inst.tolist()))), "families": fam,
            "sources": sorted(sources), "median_audible_s": float(np.median(dur))}
    return (audio, dur, pitch, inst), info


def nsynth_poly_clip(seed: int, clip_s: float = 2.0):
    audio, dur, pitch, inst = _NOTES
    rng = np.random.default_rng(seed)
    n = int(clip_s * SR)
    wave = np.zeros(n)
    T = n // HOP + 1
    act = np.full((T, 4), np.nan, np.float32)
    lab = np.zeros(T, np.float32)
    centers = np.arange(T) * HOP / SR
    t = rng.uniform(0.0, 0.3)
    while t < clip_s - 0.15:
        d = min(rng.uniform(0.15, 0.8), clip_s - t - 0.02)
        k_notes = int(rng.choice(4, p=N_NOTES_P)) + 1
        idx = None
        for _ in range(20):
            if rng.random() < 0.7:  # one instrument
                pool = np.nonzero(inst == inst[rng.integers(len(inst))])[0]
            else:
                pool = np.arange(len(inst))
            cand = rng.permutation(pool)
            pick, seen = [], set()
            for j in cand:
                if int(pitch[j]) not in seen:
                    pick.append(int(j))
                    seen.add(int(pitch[j]))
                if len(pick) == k_notes:
                    break
            if len(pick) == k_notes and min(dur[pick]) >= 0.12:
                idx = pick
                break
        if idx is None:
            t += 0.2
            continue
        d = min(d, float(min(dur[idx])))
        k = int(d * SR)
        a = int(t * SR)
        fade = min(int(0.01 * SR), k // 2)
        env = np.ones(k)
        env[k - fade:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        for j in idx:
            tone = audio[j, :k].astype(np.float64) / 32767.0
            tone = tone / max(1e-8, np.abs(tone).max())
            wave[a:a + k] += tone * env * rng.uniform(0.5, 1.0)
        inner = (centers >= t + 0.02) & (centers <= t + d - 0.03)
        edge = (centers >= t - 0.02) & (centers <= t + d + 0.02) & ~inner
        for c, j in enumerate(idx):
            act[inner, c] = float(pitch[j])
        lab[inner] = 1.0
        lab[edge & (lab == 0)] = -1.0
        t += d + (rng.uniform(0.02, 0.35) if rng.random() < 0.5 else 0.0)
    wave *= rng.uniform(0.1, 0.9) / max(1e-6, np.abs(wave).max())
    if rng.random() < 0.5:
        wave += rng.normal(0, 10 ** (rng.uniform(-70, -45) / 20), n)
    return wave.astype(np.float32), act, lab


def multi_hot(act: torch.Tensor, n_out: int, fmin: float, sigma: float = 0.7) -> torch.Tensor:
    """act [..., 4] midi or nan -> target [..., n_out]: max over notes of a Gaussian bump at each note's bin."""
    bins = torch.arange(n_out, device=act.device, dtype=torch.float32)
    tb = (act - fmin) * (BPO / 12.0)
    g = torch.exp(-0.5 * ((bins - tb.unsqueeze(-1)) / sigma) ** 2)
    g = torch.where(torch.isnan(tb).unsqueeze(-1), torch.zeros_like(g), g)
    return g.amax(-2)


def harmonic_mask(x: torch.Tensor, n_harm: int, rng: np.random.Generator, p_cut: float = 0.5, p_drop: float = 0.3) -> torch.Tensor:
    """Harmonic-channel masking (training only). x [B, C, F, T] from the HCQT: channels 0..n_harm-1 are the
    log-magnitude at the harmonics (the last channel is the periodicity ACF, never masked). Per clip: with probability
    p_cut every channel from a random k_cut in {2..8} up to the last harmonic is set to the silence floor (as when the
    upper harmonics of a high note leave the analysed range); independently, with probability p_drop, 1-2 random
    channels among 2..n_harm-1 are set to the floor. The fundamental and the sub-harmonic are never masked."""
    x = x.clone()
    for b in range(x.shape[0]):
        if rng.random() < p_cut:
            x[b, int(rng.integers(2, 9)):n_harm] = FLOOR
        if rng.random() < p_drop:
            for c in rng.choice(np.arange(2, n_harm), size=int(rng.integers(1, 3)), replace=False):
                x[b, int(c)] = FLOOR
    return x


def main() -> None:
    global _NOTES, NS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--sources", default="acoustic,electronic", help="NSynth instrument sources")
    ap.add_argument("--n-notes", type=int, default=40000, help="NSynth notes loaded")
    ap.add_argument("--n-clips", type=int, default=24000, help="synthetic clips")
    ap.add_argument("--n-nsynth", type=int, default=24000, help="NSynth clips")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    paths = from_args(args)
    NS = paths.nsynth_train
    device = args.device
    cfg = HEAD_CONFIG
    torch.manual_seed(0)
    t0 = time.time()
    _NOTES, info = load_nsynth(set(args.sources.split(",")), args.n_notes, args.workers)
    print(f"[frontend] NSynth notes {json.dumps(info)} ({time.time() - t0:.0f}s)", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        syn = pool.map(synth_poly_clip, [(i, TRAIN_MIDI, TRAIN_TIMBRES, 4, cfg["env_p"]) for i in range(args.n_clips)], chunksize=64)
        nsy = pool.map(nsynth_poly_clip, [10_000_000 + i for i in range(args.n_nsynth)], chunksize=64)
    data = syn + nsy
    W = torch.from_numpy(np.stack([d[0] for d in data]))
    A = torch.from_numpy(np.stack([d[1] for d in data]))
    L = torch.from_numpy(np.stack([d[2] for d in data]))
    del data, syn, nsy
    print(f"[frontend] {args.n_clips} synthetic + {args.n_nsynth} NSynth clips ({time.time() - t0:.0f}s)", flush=True)
    hcqt, head = build(cfg, device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    rng = np.random.default_rng(0)
    for step in range(1, args.steps + 1):
        idx = torch.from_numpy(rng.integers(0, len(W), size=args.bs))
        x = harmonic_mask(hcqt(W[idx].to(device)), len(cfg["harmonics"]), rng)
        act, lab = A[idx].to(device), L[idx].to(device)
        T = min(x.shape[-1], act.shape[1])
        logits, v = head(x[..., :T])
        act, lab = act[:, :T], lab[:, :T]
        known = lab >= 0
        target = multi_hot(act[known], cfg["n_out"], cfg["fmin_midi"])
        w = 1.0 + (args.pos_weight - 1.0) * target
        loss_p = F.binary_cross_entropy_with_logits(logits[known], target, weight=w)
        loss_v = F.binary_cross_entropy_with_logits(v[known], (lab[known] == 1).float())
        loss = loss_p + loss_v
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == args.steps:
            print(f"[frontend] step {step} loss {loss_p.item():.4f}/{loss_v.item():.4f} {time.time() - t0:.0f}s", flush=True)
    out = paths.salience_head
    paths.ensure(os.path.dirname(out))
    keep = {k: v for k, v in vars(args).items() if k not in ("root", "device")}
    torch.save({"config": cfg, "head": head.state_dict(), "nsynth": info, "args": keep}, out)
    print(f"[frontend] saved {out}", flush=True)


if __name__ == "__main__":
    main()
