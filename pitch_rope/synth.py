"""Deterministic synthesis of the training clips: harmonic tones with fixed timbres, rendered from item specs.

Everything here is a pure function of the item's seed, so clips are re-rendered instead of stored.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

SR = 16000
OUT_HZ = 25  # frame rate of the audio encoder output
LEAD, PAUSE, TAIL = 0.1, 0.6, 0.15  # seconds before the first note, default gap between two parts, after the last note
MAJOR_STEPS = [0, 2, 4, 5, 7, 9, 11]
TRAIN_TIMBRES = ["sine", "saw", "vowel_a", "square"]
HELD_TIMBRES = ["vowel_i", "pluck", "vowel_o"]
FORMANTS = {  # vowels: fixed formants (centre Hz, bandwidth Hz)
    "vowel_a": [(750.0, 110.0), (1200.0, 130.0), (2600.0, 180.0)],
    "vowel_i": [(300.0, 90.0), (2300.0, 150.0), (3000.0, 200.0)],
    "vowel_o": [(500.0, 100.0), (900.0, 120.0), (2400.0, 180.0)],
    "vowel_u": [(320.0, 80.0), (800.0, 110.0), (2300.0, 180.0)],
}
BASIC_TIMBRES = ["sine", "saw", "vowel_a", "vowel_i"]


def midi_to_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def _edge_fade(w: np.ndarray, n: int) -> np.ndarray:
    fade = int(0.01 * SR)
    env = np.ones(n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    env[:fade] = ramp
    env[-fade:] = ramp[::-1]
    w = w * env
    return w / max(1e-8, np.abs(w).max())


def render_tone(f0_hz: float, n: int, timbre: str, rng: np.random.Generator) -> np.ndarray:
    """One steady note. ``saw`` moves its whole spectrum with f0; vowels keep fixed formants (source-filter);
    ``square`` odd harmonics; ``triangle`` odd harmonics falling as 1/h^2; ``pluck`` decaying, brighter attack."""
    t = np.arange(n, dtype=np.float64) / SR
    base = 2.0 * np.pi * f0_hz * t
    if timbre in BASIC_TIMBRES:
        if timbre == "sine":
            w = np.sin(base + rng.uniform(0, 2 * np.pi))
        else:
            n_h = int(max(1, min(40, math.floor(0.45 * SR / f0_hz))))
            w = np.zeros(n, dtype=np.float64)
            for h in range(1, n_h + 1):
                fh = h * f0_hz
                if timbre == "saw":
                    gain = 1.0 / h
                else:
                    gain = sum(math.exp(-0.5 * ((fh - fc) / bw) ** 2) for fc, bw in FORMANTS[timbre]) + 0.03 / h
                w += gain * np.sin(h * base + rng.uniform(0, 2 * np.pi))
        return _edge_fade(w, n)
    n_h = int(max(1, min(40, math.floor(0.45 * SR / f0_hz))))
    w = np.zeros(n, dtype=np.float64)
    for h in range(1, n_h + 1):
        fh = h * f0_hz
        if timbre == "square":
            if h % 2 == 0:
                continue
            w += (1.0 / h) * np.sin(h * base + rng.uniform(0, 2 * np.pi))
        elif timbre == "triangle":
            if h % 2 == 0:
                continue
            w += (1.0 / h ** 2) * np.sin(h * base + rng.uniform(0, 2 * np.pi))
        elif timbre == "pluck":
            gain = (1.0 / h) * np.exp(-t * (3.0 + 1.5 * h))
            w += gain * np.sin(h * base + rng.uniform(0, 2 * np.pi))
        elif timbre in FORMANTS:
            gain = sum(math.exp(-0.5 * ((fh - fc) / bw) ** 2) for fc, bw in FORMANTS[timbre]) + 0.03 / h
            w += gain * np.sin(h * base + rng.uniform(0, 2 * np.pi))
        else:
            raise ValueError(f"unknown timbre {timbre}")
    return _edge_fade(w, n)


def render_note(midi_curve: np.ndarray, timbre: str, rng: np.random.Generator) -> np.ndarray:
    """Harmonic tone with a time-varying f0 (vibrato), used for the front-end training clips."""
    f = midi_to_hz(1.0) * 2.0 ** ((midi_curve - 1.0) / 12.0)
    phase = 2 * np.pi * np.cumsum(f) / SR
    f_mean = float(np.mean(f))
    if timbre == "sine":
        w = np.sin(phase + rng.uniform(0, 2 * np.pi))
    else:
        n_h = int(max(1, min(40, math.floor(0.45 * SR / f.max()))))
        w = np.zeros(len(f))
        for h in range(1, n_h + 1):
            fh = h * f_mean
            if timbre == "saw":
                g = 1.0 / h
            elif timbre == "square":
                g = (1.0 / h) if h % 2 else 0.0
            elif timbre == "triangle":
                g = (1.0 / h ** 2) if h % 2 else 0.0
            else:
                g = sum(math.exp(-0.5 * ((fh - fc) / bw) ** 2) for fc, bw in FORMANTS[timbre]) + 0.03 / h
            if g:
                w += g * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
    fade = min(int(0.01 * SR), len(w) // 2)
    env = np.ones(len(w))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    env[:fade] = ramp
    env[len(w) - fade:] = ramp[::-1]
    w = w * env
    return w / max(1e-8, np.abs(w).max())


def degree_to_semitone(d: int) -> int:
    octave, r = divmod(d, 7)
    return 12 * octave + MAJOR_STEPS[r]


def random_melody(rng: np.random.Generator, lengths=(5, 6, 7), deg_lo: int = -2, deg_hi: int = 6,
                  total_s: Tuple[float, float] = (2.0, 2.6)) -> Tuple[List[int], List[float], List[int]]:
    """Diatonic melody: (semitone offsets from the tonic, durations in s, scale degrees)."""
    L = int(rng.choice(lengths))
    degs = [int(rng.choice([0, 2, 4]))]
    while len(degs) < L:
        step = int(rng.choice([-3, -2, -1, 1, 2, 3], p=[0.1, 0.15, 0.25, 0.25, 0.15, 0.1]))
        d = degs[-1] + step
        if deg_lo <= d <= deg_hi:
            degs.append(d)
    durs = rng.choice([0.25, 0.375, 0.5], size=L, p=[0.3, 0.4, 0.3]).astype(np.float64)
    durs *= rng.uniform(*total_s) / durs.sum()
    return [degree_to_semitone(d) for d in degs], [float(x) for x in durs], degs


def render_item(it: Dict) -> np.ndarray:
    """Render an item spec to a 16 kHz float32 waveform. Notes are ``(start, dur, midi)`` or ``(start, dur, midi,
    timbre)`` for per-event timbres; simultaneous notes add up."""
    rng = np.random.default_rng(it["seed"])
    end = max(ev[0] + ev[1] for ev in it["events"]) + TAIL
    wave = np.zeros(int(round(end * SR)), dtype=np.float64)
    for ev in it["events"]:
        s, d, m = ev[:3]
        a = int(round(s * SR))
        n = int(round((d - 0.02) * SR))
        midi = m + it["cents"] / 100.0 + rng.uniform(-3, 3) / 100.0
        wave[a:a + n] += render_tone(midi_to_hz(midi), n, ev[3] if len(ev) > 3 else it["timbre"], rng)
    return (it["amp"] * wave).astype(np.float32)


def level_features(wave: np.ndarray, n_frames: int) -> np.ndarray:
    """Two key-invariant frame scalars at the encoder frame rate: clip-normalised level (dB / 30, floored at -2)
    and its change. [n_frames, 2]."""
    hop = SR // OUT_HZ
    pad = n_frames * hop - len(wave)
    w = np.pad(wave, (0, max(0, pad)))[: n_frames * hop].reshape(n_frames, hop)
    db = 10 * np.log10((w.astype(np.float64) ** 2).mean(1) + 1e-10)
    lev = np.clip((db - db.max()) / 30.0, -2.0, 0.0)
    dlev = np.concatenate([[0.0], np.diff(lev)])
    return np.stack([lev, dlev], 1).astype(np.float32)
