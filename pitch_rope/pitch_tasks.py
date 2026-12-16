"""Item generators of the 17 pitch tasks (plus the counting / note-naming tasks) and the split definitions.

All items are synthesised inside each split's own register, timbres and tuning; the training splits use MIDI 43-79,
the four training timbres and A440 +-8 cents; no external recording is used. An item is a dict of the clip's note
events, answer, question index and render seed; ``synth.render_item`` turns it into audio.

Tasks (names as stored in the items):
  relational     interval, contour, same_diff, transpose, same_diff_register, chord_quality, dyad_simul, chord_count,
                 prog_same
  naming/count   register_band, note_pitch, seq_pitches, chord_pitches, seq_count
  retention      timbre_same, timbre_id, rhythm_faster
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .questions import FORMATS, EXTRA_TASKS, QUESTIONS
from .synth import HELD_TIMBRES, LEAD, PAUSE, TAIL, TRAIN_TIMBRES, random_melody

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SOLFEGE = ["do", "do#", "re", "re#", "mi", "fa", "fa#", "sol", "sol#", "la", "la#", "si"]
BASE_TASKS = ["interval", "contour", "same_diff", "transpose"]
NEW_TASKS = ["timbre_same", "timbre_id", "rhythm_faster", "register_band", "same_diff_register"]
CHORD_TASKS = ["chord_quality", "dyad_simul", "chord_count", "prog_same"]

SPLITS = {
    "train": dict(n=6000, notes=(43, 79), timbres=TRAIN_TIMBRES, detune=False, seed=101),
    "val": dict(n=100, notes=(43, 79), timbres=TRAIN_TIMBRES, detune=False, seed=102),
    "iid": dict(n=150, notes=(43, 79), timbres=TRAIN_TIMBRES, detune=False, seed=103),
    "register_high": dict(n=150, notes=(81, 96), timbres=TRAIN_TIMBRES, detune=False, seed=104),
    "register_low": dict(n=150, notes=(30, 42), timbres=TRAIN_TIMBRES, detune=False, seed=105),
    "timbre_heldout": dict(n=150, notes=(43, 79), timbres=HELD_TIMBRES, detune=False, seed=106),
    "detuned": dict(n=150, notes=(43, 79), timbres=TRAIN_TIMBRES, detune=True, seed=107),
}
UNCHANGED_SPLITS = ["iid", "register_high", "register_low", "timbre_heldout", "detuned"]  # fixed-timing splits
ALL_SPLITS = ["val", "iid", "register_high", "register_low", "timbre_heldout", "detuned", "long_gap", "train"]

N_NEW = {  # retention / naming items per split
    "train": {"timbre_same": 1600, "timbre_id": 1600, "rhythm_faster": 1600, "register_band": 2000, "same_diff_register": 2000},
    "val": dict.fromkeys(NEW_TASKS, 50),
}
for _s in UNCHANGED_SPLITS:
    N_NEW[_s] = dict.fromkeys(NEW_TASKS, 150)
N_NEW["timbre_heldout"]["timbre_id"] = 0  # held-out timbres have no name in the answer set
TIMBRE_WORD = {"sine": "sine", "saw": "saw", "square": "square", "vowel_a": "vowel"}

CHORD_TYPES = {"major": [0, 4, 7], "minor": [0, 3, 7], "diminished": [0, 3, 6], "augmented": [0, 4, 8],
               "dominant seventh": [0, 4, 7, 10], "major seventh": [0, 4, 7, 11], "minor seventh": [0, 3, 7, 10],
               "half diminished": [0, 3, 6, 10], "sus2": [0, 2, 7], "sus4": [0, 5, 7]}
NO_INVERSION = ("augmented", "sus2", "sus4")  # symmetric, or an inversion that is another chord's root position
N_CHORD = {"train": 2000, "val": 50}
for _s in UNCHANGED_SPLITS:
    N_CHORD[_s] = 150
N_EXTRA = {"seq_count": 2000, "note_pitch": 2500, "seq_pitches": 1500, "chord_pitches": 2000}


@dataclass
class Timing:
    """Time structure of the wide-timing splits (train, val, long_gap). ``None`` fields keep the defaults."""

    half_s: Tuple[float, float]  # duration of one melody of a two-part item
    one_s: Tuple[float, float]  # duration of a one-melody item
    seg_s: Tuple[float, float]  # duration of one pulse train
    pause: float = PAUSE  # gap between the two parts (redrawn by ``make_timed`` before every attempt)
    lengths: Tuple[int, ...] = (3, 4, 5, 6, 7, 8)  # melody lengths


def _melody(rng, total_s, timing: Optional[Timing]):
    if timing is None:
        return random_melody(rng, total_s=total_s)
    one_part = total_s == (1.8, 2.4)  # contour / register_band ask for this range; two-part items for (1.6, 2.2)
    return random_melody(rng, lengths=timing.lengths, total_s=timing.one_s if one_part else timing.half_s)


def fmt_signed(x: int) -> str:
    return "0" if x == 0 else f"{x:+d}"


def _place(span_lo: int, span_hi: int, lo: int, hi: int, rng) -> int:
    """Random base so that base+span_lo >= lo and base+span_hi <= hi (caller checks feasibility)."""
    return int(rng.integers(lo - span_lo, hi - span_hi + 1))


def make_item(task: str, cfg: Dict, rng: np.random.Generator, timing: Optional[Timing] = None) -> Dict:
    """interval / contour / same_diff / transpose."""
    pause = PAUSE if timing is None else timing.pause
    lo, hi = cfg["notes"]
    timbre = str(rng.choice(cfg["timbres"]))
    cents = float(rng.choice([-1, 1]) * rng.uniform(30, 50)) if cfg["detune"] else float(rng.uniform(-8, 8))
    for _ in range(1000):
        if task == "interval":
            i = int(rng.integers(-12, 13))
            if abs(i) > hi - lo:
                continue
            base = _place(min(0, i), max(0, i), lo, hi, rng)
            d1, d2 = rng.uniform(0.35, 0.6, size=2)
            events = [(LEAD, d1, base), (LEAD + d1 + 0.08, d2, base + i)]
            answer, info = fmt_signed(i), dict(interval=i)
            break
        semis, durs, _ = _melody(rng, (1.8, 2.4) if task == "contour" else (1.6, 2.2), timing)
        if task == "contour":
            if max(semis) - min(semis) > hi - lo:
                continue
            base = _place(min(semis), max(semis), lo, hi, rng)
            t, events = LEAD, []
            for s, d in zip(semis, durs):
                events.append((t, d, base + s))
                t += d
            steps = np.diff(semis).tolist()
            answer, info = " ".join(fmt_signed(int(x)) for x in steps), dict(steps=steps)
            break
        shift = int(rng.integers(-6, 7))
        second = list(semis)
        lure = False
        if task == "same_diff" and rng.random() < 0.5:
            for _ in range(50):
                j = int(rng.integers(0, len(semis)))
                cand = list(semis)
                cand[j] += int(rng.choice([-2, -1, 1, 2]))
                if not np.any(np.diff(cand) == 0):
                    second, lure = cand, True
                    break
            if not lure:
                continue
        second = [s + shift for s in second]
        all_notes = semis + second
        if max(all_notes) - min(all_notes) > hi - lo:
            continue
        base = _place(min(all_notes), max(all_notes), lo, hi, rng)
        t, events = LEAD, []
        for s, d in zip(semis, durs):
            events.append((t, d, base + s))
            t += d
        t += pause
        for s, d in zip(second, durs):
            events.append((t, d, base + s))
            t += d
        if task == "same_diff":
            answer, info = ("B" if lure else "A"), dict(shift=shift, lure=lure)
        else:
            answer, info = fmt_signed(shift), dict(shift=shift)
        break
    else:
        raise RuntimeError(f"could not place a {task} item in notes {lo}-{hi}")
    tempo = float(rng.uniform(0.9, 1.1))
    events = [(LEAD + (s - LEAD) * tempo, d * tempo, m) for s, d, m in events]
    return dict(task=task, timbre=timbre, cents=cents, events=events, answer=answer, info=info,
                q=int(rng.integers(0, len(QUESTIONS[task]))), amp=float(rng.uniform(0.3, 0.9)),
                seed=int(rng.integers(1 << 31)))


def band(mean_midi: float) -> str:
    return "low" if mean_midi < 55 else ("high" if mean_midi > 67 else "middle")


def make_new_item(task: str, cfg: Dict, rng: np.random.Generator, timing: Optional[Timing] = None) -> Dict:
    """timbre_same / timbre_id / rhythm_faster / register_band / same_diff_register."""
    pause = PAUSE if timing is None else timing.pause
    seg_range = (1.6, 2.0) if timing is None else timing.seg_s
    lo, hi = cfg["notes"]
    timbres = cfg["timbres"]
    timbre = str(rng.choice(timbres))
    cents = float(rng.choice([-1, 1]) * rng.uniform(30, 50)) if cfg["detune"] else float(rng.uniform(-8, 8))
    L = LEAD
    for _ in range(1000):
        if task in ("timbre_same", "timbre_id"):
            n_notes = int(rng.integers(1, 4))
            notes = [int(rng.integers(lo, hi + 1)) for _ in range(n_notes)]
            durs = rng.uniform(0.3, 0.55, size=n_notes)
            events, t = [], L
            if task == "timbre_id":
                for m, d in zip(notes, durs):
                    events.append((t, float(d), m))
                    t += float(d)
                answer, info = TIMBRE_WORD[timbre], {}
            else:
                same = rng.random() < 0.5
                t2 = timbre if same or len(timbres) < 2 else str(rng.choice([x for x in timbres if x != timbre]))
                notes2 = [int(rng.integers(lo, hi + 1)) for _ in range(n_notes)]
                for m, d in zip(notes, durs):
                    events.append((t, float(d), m, timbre))
                    t += float(d)
                t += pause
                for m, d in zip(notes2, durs):
                    events.append((t, float(d), m, t2))
                    t += float(d)
                answer, info = ("A" if t2 == timbre else "B"), {"timbre2": t2}
            break
        if task == "rhythm_faster":
            m = int(rng.integers(lo, hi + 1))
            r1 = rng.uniform(3.0, 6.0)
            ratio = rng.uniform(1.15, 1.7)
            first_faster = rng.random() < 0.5
            rates = (r1 * ratio, r1) if first_faster else (r1, r1 * ratio)
            events, t = [], L
            for k, r in enumerate(rates):
                seg = rng.uniform(*seg_range)
                n_p = int(seg * r)
                for p in range(n_p):
                    events.append((t + p / r, 0.07, m))
                t += seg + pause
            answer, info = ("A" if first_faster else "B"), {"ratio": float(ratio)}
            break
        semis, durs, _ = _melody(rng, (1.8, 2.4) if task == "register_band" else (1.6, 2.2), timing)
        if task == "register_band":
            if max(semis) - min(semis) > hi - lo:
                continue
            base = _place(min(semis), max(semis), lo, hi, rng)
            events, t = [], L
            for s, d in zip(semis, durs):
                events.append((t, d, base + s))
                t += d
            mean = float(np.mean([e[2] for e in events]))
            answer, info = band(mean), {"mean_midi": mean}
            break
        # same_diff_register
        shift = int(rng.choice([-1, 1]) * rng.integers(2, 7))
        second, lure = list(semis), False
        if rng.random() < 0.5:
            for _ in range(50):
                j = int(rng.integers(0, len(semis)))
                cand = list(semis)
                cand[j] += int(rng.choice([-2, -1, 1, 2]))
                if not np.any(np.diff(cand) == 0):
                    second, lure = cand, True
                    break
            if not lure:
                continue
        second = [s + shift for s in second]
        all_notes = semis + second
        if max(all_notes) - min(all_notes) > hi - lo:
            continue
        base = _place(min(all_notes), max(all_notes), lo, hi, rng)
        events, t = [], L
        for s, d in zip(semis, durs):
            events.append((t, d, base + s))
            t += d
        t += pause
        for s, d in zip(second, durs):
            events.append((t, d, base + s))
            t += d
        answer = f"{'B' if lure else 'A'} {'higher' if shift > 0 else 'lower'}"
        info = {"shift": shift, "lure": lure}
        break
    else:
        raise RuntimeError(f"could not place {task} in {lo}-{hi}")
    tempo = float(rng.uniform(0.9, 1.1)) if task != "rhythm_faster" else 1.0
    events = [(L + (e[0] - L) * tempo, e[1] * tempo) + tuple(e[2:]) for e in events]
    return dict(task=task, timbre=timbre, cents=cents, events=events, answer=answer, info=info,
                q=int(rng.integers(0, len(QUESTIONS[task]))), amp=float(rng.uniform(0.3, 0.9)), seed=int(rng.integers(1 << 31)))


def _voicing(root: int, iv: List[int], inv: int) -> List[int]:
    notes = [root + i for i in iv]
    for _ in range(inv):
        notes = notes[1:] + [notes[0] + 12]
    return notes


def _fits(notes: List[int], lo: int, hi: int) -> bool:
    return min(notes) >= lo and max(notes) <= hi


def make_chord_item(task: str, cfg: Dict, rng: np.random.Generator) -> Dict:
    """chord_quality / dyad_simul / chord_count / prog_same."""
    lo, hi = cfg["notes"]
    timbre = str(rng.choice(cfg["timbres"]))
    cents = float(rng.choice([-1, 1]) * rng.uniform(30, 50)) if cfg["detune"] else float(rng.uniform(-8, 8))
    L = LEAD
    for _ in range(2000):
        events, info = [], {}
        if task == "chord_quality":
            name = str(rng.choice(list(CHORD_TYPES)))
            iv = CHORD_TYPES[name]
            inv = 0 if (name in NO_INVERSION or rng.random() < 0.5) else int(rng.integers(1, len(iv)))
            root = int(rng.integers(lo, hi + 1))
            notes = _voicing(root, iv, inv)
            if not _fits(notes, lo, hi):
                continue
            d = float(rng.uniform(1.0, 2.5))
            events = [(L, d, m) for m in notes]
            answer, info = name, dict(inversion=inv, root=root)
        elif task == "dyad_simul":
            iv = int(rng.integers(1, 13))
            m0 = int(rng.integers(lo, hi + 1))
            if m0 + iv > hi:
                continue
            d = float(rng.uniform(1.0, 2.5))
            events = [(L, d, m0), (L, d, m0 + iv)]
            answer, info = str(iv), dict(interval=iv)
        elif task == "chord_count":
            k = int(rng.integers(1, 5))
            if hi - lo + 1 < k:
                continue
            notes = sorted(rng.choice(np.arange(lo, hi + 1), size=k, replace=False).tolist())
            d = float(rng.uniform(1.0, 2.5))
            events = [(L, d, int(m)) for m in notes]
            answer, info = str(k), dict(notes=notes)
        else:  # prog_same
            names = [str(rng.choice(list(CHORD_TYPES))) for _ in range(3)]
            roots = [0] + [int(rng.integers(-5, 6)) for _ in range(2)]
            durs = [float(rng.uniform(0.5, 0.9)) for _ in range(3)]
            second_names = list(names)
            lure = rng.random() < 0.5
            if lure:
                j = int(rng.integers(0, 3))
                second_names[j] = str(rng.choice([n for n in CHORD_TYPES if CHORD_TYPES[n] != CHORD_TYPES[names[j]]]))
            shift = int(rng.integers(-6, 7))
            first = [[r + i for i in CHORD_TYPES[n]] for r, n in zip(roots, names)]
            second = [[r + shift + i for i in CHORD_TYPES[n]] for r, n in zip(roots, second_names)]
            span = [m for ch in first + second for m in ch]
            if max(span) - min(span) > hi - lo:
                continue
            base = _place(min(span), max(span), lo, hi, rng)
            pause = float(rng.uniform(*cfg.get("pause", (0.3, 3.0))))
            t = L
            for ch, d in zip(first, durs):
                events += [(t, d, base + m) for m in ch]
                t += d
            t += pause
            for ch, d in zip(second, durs):
                events += [(t, d, base + m) for m in ch]
                t += d
            if t + TAIL > cfg.get("end_max", 8.0) or sum(durs) + pause > 5.0:
                continue
            answer, info = ("B" if lure else "A"), dict(shift=shift, lure=lure, names=names, second=second_names, pause=pause)
        break
    else:
        raise RuntimeError(f"could not place {task} in {lo}-{hi}")
    n_sim = max(sum(1 for e in events if e[0] == s0) for s0 in {e[0] for e in events})
    return dict(task=task, timbre=timbre, cents=cents, events=events, answer=answer, info=info,
                q=int(rng.integers(0, len(QUESTIONS[task]))), amp=float(rng.uniform(0.3, 0.9)) / n_sim,
                seed=int(rng.integers(1 << 31)))


# --------------------------------------------------------------------------------------------------
# wide-timing items (train / val / long_gap)
# --------------------------------------------------------------------------------------------------
TWO_PART_EQUAL = ("same_diff", "transpose", "same_diff_register", "timbre_same")
LONG_GAP_TASKS = ["same_diff", "transpose", "same_diff_register", "timbre_same", "rhythm_faster"]


def onset_lag(it: Dict):
    """Onset of the second part minus onset of the first, or None for one-part items."""
    on = sorted(e[0] for e in it["events"])
    if it["task"] in TWO_PART_EQUAL:
        return on[len(on) // 2] - on[0]
    if it["task"] == "rhythm_faster":
        k = int(np.argmax(np.diff(on)))
        return on[k + 1] - on[0]
    return None


def clip_end(it: Dict) -> float:
    return max(e[0] + e[1] for e in it["events"]) + TAIL


def make_timed(task: str, cfg: Dict, rng, timing: Timing, pause_range, lag_ok, end_max) -> Dict:
    for _ in range(500):
        timing.pause = float(rng.uniform(*pause_range))
        it = make_item(task, cfg, rng, timing) if task in BASE_TASKS else make_new_item(task, cfg, rng, timing)
        lag = onset_lag(it)
        if clip_end(it) <= end_max and (lag is None or lag_ok(lag)):
            it["info"] = dict(it.get("info", {}), pause=timing.pause, lag=lag)
            return it
    raise RuntimeError(f"could not build {task} within the timing constraints")


def _finish(items: List[Dict], rng, split: str) -> List[Dict]:
    order = rng.permutation(len(items))
    items = [items[i] for i in order]
    for k, it in enumerate(items):
        it["split"], it["idx"] = split, k
    return items


def build_fixed_timing_split(split: str) -> List[Dict]:
    """iid / register_* / timbre_heldout / detuned: the four base tasks plus the retention and naming tasks, default timing."""
    cfg = SPLITS[split]
    rng = np.random.default_rng(cfg["seed"])
    base = [make_item(t, cfg, rng) for t in BASE_TASKS for _ in range(cfg["n"])]
    base = _finish(base, rng, split)
    rng = np.random.default_rng(cfg["seed"] + 5000)
    new = [make_new_item(t, cfg, rng) for t in NEW_TASKS for _ in range(N_NEW[split][t])]
    return _finish([dict(it) for it in base] + new, rng, split)


def build_wide_timing_split(split: str) -> List[Dict]:
    """train / val / long_gap."""
    if split == "long_gap":
        cfg = dict(SPLITS["iid"])
        rng = np.random.default_rng(9100)
        timing = Timing(half_s=(1.6, 3.0), one_s=(1.6, 3.0), seg_s=(1.6, 3.0))
        items = [make_timed(t, cfg, rng, timing, (3.0, 7.5), lambda x: 6.0 <= x <= 9.0, 12.5)
                 for t in LONG_GAP_TASKS for _ in range(150)]
    else:
        cfg = SPLITS[split]
        rng = np.random.default_rng(cfg["seed"] + 7000)
        timing = Timing(half_s=(1.2, 3.5), one_s=(1.5, 4.0), seg_s=(1.2, 3.5))
        items = [make_timed(t, cfg, rng, timing, (0.3, 3.0), lambda x: x <= 5.0, 8.0) for t in BASE_TASKS for _ in range(cfg["n"])]
        items += [make_timed(t, cfg, rng, timing, (0.3, 3.0), lambda x: x <= 5.0, 8.0)
                  for t in NEW_TASKS for _ in range(N_NEW[split][t])]
    return _finish(items, rng, split)


def build_pitch_split(split: str) -> List[Dict]:
    """Items of one split of the pitch-task data, in the order they are stored."""
    items = build_fixed_timing_split(split) if split in UNCHANGED_SPLITS else build_wide_timing_split(split)
    new = []
    if split in N_CHORD:
        cfg = dict(SPLITS[split])
        rng = np.random.default_rng(cfg["seed"] + 8000)
        new = [make_chord_item(t, cfg, rng) for t in CHORD_TASKS for _ in range(N_CHORD[split])]
    items = [dict(it) for it in items] + new
    rng = np.random.default_rng(4242)
    items = [items[i] for i in rng.permutation(len(items))]
    for k, it in enumerate(items):
        it["split"], it["idx"] = split, k
    return items


# --------------------------------------------------------------------------------------------------
# counting / note-naming tasks and the dyad monitor sets
# --------------------------------------------------------------------------------------------------
def pitch_name(m: int, fmt: str) -> str:
    if fmt == "spn":
        return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"
    if fmt == "midi":
        return str(m)
    return SOLFEGE[m % 12]


def make_extra_item(task: str, notes, timbres, rng: np.random.Generator, detune: bool = False) -> Dict:
    lo, hi = notes
    timbre = str(rng.choice(timbres))
    cents = float(rng.choice([-1, 1]) * rng.uniform(30, 50)) if detune else float(rng.uniform(-8, 8))
    q = int(rng.integers(0, len(QUESTIONS[task])))
    fmt = FORMATS[task][q] if task in FORMATS else None
    n_sim = 1
    if task == "seq_count":
        n = int(rng.integers(2, 11))
        for _ in range(1000):  # random walk with repeats (step 0) about a fifth of the time
            steps = [0 if rng.random() < 0.2 else int(rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])) for _ in range(n - 1)]
            rel = np.concatenate([[0], np.cumsum(steps)]).astype(int)
            if rel.max() - rel.min() <= hi - lo:
                break
        base = int(rng.integers(lo - rel.min(), hi - rel.max() + 1))
        legato = rng.random() < 0.5
        t, events = LEAD, []
        for r in rel:
            d = float(rng.uniform(0.15, 0.45))
            events.append((t, d, int(base + r)))
            t += d + (0.0 if legato else float(rng.uniform(0.04, 0.15)))
        answer, info = str(n), dict(n=n, legato=bool(legato), repeats=int(sum(s == 0 for s in steps)))
    elif task == "note_pitch":
        m = int(rng.integers(lo, hi + 1))
        events = [(LEAD, float(rng.uniform(0.6, 1.4)), m)]
        answer, info = pitch_name(m, fmt), dict(midi=m, fmt=fmt)
    elif task == "seq_pitches":
        n = int(rng.integers(3, 6))
        for _ in range(1000):
            ms = [int(rng.integers(lo, hi + 1))]
            for _ in range(n - 1):
                ms.append(ms[-1] + int(rng.integers(-12, 13)))
            if min(ms) >= lo and max(ms) <= hi:
                break
        t, events = LEAD, []
        for m in ms:
            d = float(rng.uniform(0.3, 0.6))
            events.append((t, d, m))
            t += d + float(rng.uniform(0.0, 0.1))
        answer, info = " ".join(pitch_name(m, fmt) for m in ms), dict(midi=ms, fmt=fmt)
    elif task == "chord_pitches":
        k = int(rng.integers(2, 5))
        for _ in range(1000):
            ivs = rng.integers(1, 10, size=k - 1)
            rel = np.concatenate([[0], np.cumsum(ivs)]).astype(int)
            if rel[-1] <= min(24, hi - lo):
                break
        base = int(rng.integers(lo, hi - rel[-1] + 1))
        ms = [int(base + r) for r in rel]
        d = float(rng.uniform(1.0, 2.0))
        events = [(LEAD, d, m) for m in ms]
        n_sim = k
        answer, info = " ".join(pitch_name(m, fmt) for m in ms), dict(midi=ms, fmt=fmt)
    else:
        raise ValueError(task)
    return dict(task=task, timbre=timbre, cents=cents, events=events, answer=answer, info=info, q=q,
                amp=float(rng.uniform(0.3, 0.9)) / n_sim, seed=int(rng.integers(1 << 31)))


DEV_TIMBRES = ["triangle", "vowel_u"]  # monitor timbres, never in training or in the test splits


def dyads(timbres, n_per_timbre: int, seed: int) -> List[Dict]:
    """Simultaneous two-note items, 1-12 semitones apart, in the training register."""
    rng = np.random.default_rng(seed)
    items = []
    for timbre in timbres:
        for _ in range(n_per_timbre):
            k = int(rng.integers(1, 13))
            m0 = int(rng.integers(43, 79 - k + 1))
            d = float(rng.uniform(1.0, 2.5))
            items.append(dict(task="dyad_simul", timbre=timbre, cents=float(rng.uniform(-8, 8)),
                              events=[(LEAD, d, m0), (LEAD, d, m0 + k)], answer=str(k), q=0,
                              amp=float(rng.uniform(0.3, 0.9)) / 2, seed=int(rng.integers(1 << 31))))
    return items


def dev_dyad_items(seed: int = 20261202, n_per: int = 10) -> List[Dict]:
    """The 120-item dyad monitor set evaluated during training (k = 1..12, 10 each, dev timbres)."""
    rng = np.random.default_rng(seed)
    items = []
    for k in range(1, 13):
        for _ in range(n_per):
            m0 = int(rng.integers(43, 79 - k + 1))
            d = float(rng.uniform(1.0, 2.5))
            items.append(dict(task="dyad_simul", timbre=str(rng.choice(DEV_TIMBRES)), cents=float(rng.uniform(-8, 8)),
                              events=[(LEAD, d, m0), (LEAD, d, m0 + k)], answer=str(k),
                              q=int(rng.integers(0, len(QUESTIONS["dyad_simul"]))),
                              amp=float(rng.uniform(0.3, 0.9)) / 2, seed=int(rng.integers(1 << 31)), split="dev_dyads"))
    return items


EXTRA_SPLIT_SEEDS = {"train": 20261204, "val": 20261205, "eval_iid": 20261206, "eval_octave": 20261207, "eval_timbre": 20261208}
EXTRA_SPLITS = ["val", "eval_iid", "eval_octave", "eval_timbre", "train", "dev_dyads_big"]


def build_extra_split(split: str) -> List[Dict]:
    """Counting / note-naming split (``train``, ``val``, ``eval_*``) or the large dev dyad set (``dev_dyads_big``)."""
    if split == "dev_dyads_big":  # 600 simultaneous dyads per monitor timbre
        items = dyads(DEV_TIMBRES, 600, 4)
        for k, it in enumerate(items):
            it["split"], it["idx"] = "dev_dyads_big", k
        return items
    rng = np.random.default_rng(EXTRA_SPLIT_SEEDS[split])
    tr = (43, 79)
    if split == "train":
        items = [make_extra_item(t, tr, TRAIN_TIMBRES, rng) for t in EXTRA_TASKS for _ in range(N_EXTRA[t])]
    elif split in ("val", "eval_iid"):
        n = 50 if split == "val" else 150
        items = [make_extra_item(t, tr, TRAIN_TIMBRES, rng) for t in EXTRA_TASKS for _ in range(n)]
    elif split == "eval_octave":
        items = []
        for band_name, notes in (("low", (30, 42)), ("high", (81, 96))):
            for _ in range(150):
                it = make_extra_item("note_pitch", notes, TRAIN_TIMBRES, rng)
                it["info"]["band"] = band_name
                items.append(it)
    elif split == "eval_timbre":
        items = [make_extra_item(t, tr, HELD_TIMBRES, rng) for t in EXTRA_TASKS for _ in range(100)]
    else:
        raise ValueError(split)
    items = [items[i] for i in rng.permutation(len(items))]
    for k, it in enumerate(items):
        it["split"], it["idx"] = f"extra_{split}", k
    return items
