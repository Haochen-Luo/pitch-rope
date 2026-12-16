#!/usr/bin/env python3
"""Turn the downloaded replay corpora into the per-category manifests the later steps read.

Sub-commands (run in this order, after download.py; every path below is under <root>/data/replay):

  extract        unpack the archives in raw/ (LibriSpeech dev-clean and train-clean-100, AISHELL-1 with only its
                 train speakers, the Clotho archive); finished steps leave a .done marker and are skipped on a rerun
  unpack         unpack the Clotho development / evaluation audio (.7z) with the pure-Python un7z.py
  asr            manifests/librispeech_train.jsonl, aishell_train.jsonl (utterances <= 15 s)
  silence        1000 non-speech segments cut from LibriSpeech (0.5-3 s) -> raw/silence/*.wav + manifests/silence.jsonl
  noise          300 white / pink / brown noise clips (1-5 s, -70..-45 dBFS) -> raw/noise/*.wav + manifests/noise.jsonl
  clotho-score   audio fingerprint of every Clotho clip against MMAU test-mini (needs the MMAU download)
  clotho-verify  waveform check of the top candidates
  clotho-write   --threshold T: manifests/clotho.jsonl (clips without MMAU duplicates) and clotho_excluded.jsonl
  magpie         manifests/spoken_qa_{en,zh}.jsonl, dev_spoken_{en,zh}.jsonl, text_only.jsonl (needs the VoiceBench
                 download for decontamination)
  all-asr        asr + silence + noise

    python data/replay/prepare_manifests.py extract
    python data/replay/prepare_manifests.py clotho-write --threshold T

Paths inside the manifests are relative to raw/. Segment detection for ``silence`` (conservative, energy based), per
utterance: frame RMS in dBFS (25 ms window, 10 ms hop); floor = 5th percentile, speech = 95th percentile; the utterance
is used only if speech - floor >= 30 dB; non-speech frames are those < floor + 6 dB; runs of non-speech are shrunk by
150 ms at each end and kept if >= 0.5 s; from the longest such run the whole shrunk run is cut (capped at 3 s, seeded
random offset if longer); its loudest 25 ms frame must still be < floor + 8 dB, and it must not be digital silence
(RMS < -100 dBFS). At most one segment per utterance and at most 8 per speaker; 1000 drawn with a fixed seed by weighted
sampling without replacement (weight = min(run length, 3 s)) to favour longer segments.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import tarfile  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pitch_rope.paths import from_args  # noqa: E402

MAXDUR = 15.0
SEED = 20261201


# ------------------------------------------------------------------------------------------------ extract / unpack
def untar(archive: str, dest: str) -> None:
    with tarfile.open(archive, "r:*") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # Python without extraction filters
            tf.extractall(dest)


def extract(raw: str) -> None:
    ls = os.path.join(raw, "librispeech")
    for part in ("train-clean-100", "dev-clean"):
        marker = os.path.join(ls, "extracted", f".{part}.done")
        if os.path.exists(marker):
            print(f"[extract] librispeech {part}: already done", flush=True)
            continue
        os.makedirs(os.path.join(ls, "extracted"), exist_ok=True)
        untar(os.path.join(ls, f"{part}.tar.gz"), os.path.join(ls, "extracted"))
        open(marker, "w").close()
        n = len(glob.glob(os.path.join(ls, "extracted", "LibriSpeech", part, "*", "*", "*.flac")))
        print(f"[extract] librispeech {part}: {n} flac", flush=True)

    # AISHELL-1: the outer archives, then only the nested per-speaker tar.gz files whose members are under train/
    x = os.path.join(raw, "aishell1", "extracted")
    os.makedirs(x, exist_ok=True)
    if not os.path.exists(os.path.join(x, ".outer.done")):
        for name in ("data_aishell.tgz", "resource_aishell.tgz"):
            untar(os.path.join(raw, "aishell1", "raw", "33", name), x)
        open(os.path.join(x, ".outer.done"), "w").close()
    wav = os.path.join(x, "data_aishell", "wav")
    n = ntr = 0
    for t in sorted(glob.glob(os.path.join(wav, "*.tar.gz"))):
        n += 1
        with tarfile.open(t, "r:gz") as tf:
            first = tf.next()
        if first is not None and first.name.startswith("train/"):
            ntr += 1
            if not os.path.exists(t + ".done"):
                untar(t, wav)
                open(t + ".done", "w").close()
        else:
            print(f"[extract] aishell skip {os.path.basename(t)}: {first.name if first else None}", flush=True)
    print(f"[extract] aishell nested tars={n} train={ntr} wav={len(glob.glob(os.path.join(wav, 'train', '*', '*.wav')))}",
          flush=True)

    # Clotho: one complete archive part -> Clotho/*.7z + csv
    cx = os.path.join(raw, "clotho", "extracted")
    if not os.path.exists(os.path.join(cx, ".tar.done")):
        os.makedirs(cx, exist_ok=True)
        untar(os.path.join(raw, "clotho", "raw", "Clotho.tar.gz.00"), cx)
        open(os.path.join(cx, ".tar.done"), "w").close()
    print(f"[extract] clotho: {sorted(os.listdir(os.path.join(cx, 'Clotho')))}", flush=True)


def unpack(raw: str, workers: int) -> None:
    from un7z import extract_archive

    src = os.path.join(raw, "clotho", "extracted", "Clotho")
    out = os.path.join(raw, "clotho", "extracted", "audio")
    for split in ("development", "evaluation"):
        for a in sorted(glob.glob(os.path.join(src, f"*{split}*.7z"))):
            extract_archive(a, out, workers)


# ------------------------------------------------------------------------------------------------ ASR manifests
def info(path: str):
    i = sf.info(path)
    return path, i.frames / i.samplerate, i.samplerate, i.channels


def build_asr(raw: str, md: str, workers: int) -> None:
    ls_dir = os.path.join(raw, "librispeech", "extracted", "LibriSpeech", "train-clean-100")
    ai_dir = os.path.join(raw, "aishell1", "extracted", "data_aishell")
    os.makedirs(md, exist_ok=True)
    ls = []
    for tf in sorted(glob.glob(os.path.join(ls_dir, "*", "*", "*.trans.txt"))):
        d = os.path.dirname(tf)
        for line in open(tf, encoding="utf-8"):
            uid, text = line.rstrip("\n").split(" ", 1)
            ls.append((uid, os.path.join(d, uid + ".flac"), text))
    with Pool(workers) as pool:
        inf = pool.map(info, [p for _, p, _ in ls], chunksize=64)
    kept = []
    for (uid, p, text), (_, dur, sr, ch) in zip(ls, inf):
        if dur <= MAXDUR:
            kept.append({"id": f"ls_{uid}", "path": os.path.relpath(p, raw), "text": text, "duration": round(dur, 3),
                         "speaker": uid.split("-")[0]})
    with open(os.path.join(md, "librispeech_train.jsonl"), "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[asr] librispeech: {len(kept)}/{len(ls)} utterances <= {MAXDUR:.0f} s", flush=True)

    trans = {}
    for line in open(os.path.join(ai_dir, "transcript", "aishell_transcript_v0.8.txt"), encoding="utf-8"):
        parts = line.strip().split()
        if len(parts) >= 2:
            trans[parts[0]] = "".join(parts[1:])
    wavs = sorted(glob.glob(os.path.join(ai_dir, "wav", "train", "*", "*.wav")))
    with Pool(workers) as pool:
        inf = pool.map(info, wavs, chunksize=256)
    kept = []
    for p, dur, sr, ch in inf:
        uid = os.path.basename(p)[:-4]
        if uid not in trans:
            continue
        if dur <= MAXDUR:
            kept.append({"id": f"aishell_{uid}", "path": os.path.relpath(p, raw), "text": trans[uid],
                         "duration": round(dur, 3), "speaker": os.path.basename(os.path.dirname(p))})
    with open(os.path.join(md, "aishell_train.jsonl"), "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[asr] aishell: {len(kept)}/{len(wavs)} utterances <= {MAXDUR:.0f} s with transcript", flush=True)


# ------------------------------------------------------------------------------------------------ silence / noise
def frame_db(y: np.ndarray, win: int = 400, hop: int = 160) -> np.ndarray:
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt((y[idx].astype(np.float64) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(rms + 1e-10)


def silence_candidate(args):
    path, seed = args
    y, sr = sf.read(path, dtype="float32")
    if sr != 16000 or y.ndim != 1:
        return None
    db = frame_db(y)
    floor, speech = np.percentile(db, 5), np.percentile(db, 95)
    if speech - floor < 30:
        return {"path": path, "ok": False}
    quiet = db < floor + 6
    runs, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            runs.append((start, i))
            start = None
    margin = 15  # frames of 10 ms
    best = None
    for a, b in runs:
        a2, b2 = a + margin, b - margin
        if b2 - a2 >= 50 and (best is None or b2 - a2 > best[1] - best[0]):
            best = (a2, b2)
    if best is None:
        return {"path": path, "ok": False}
    rng = random.Random(f"{seed}:{path}")
    run_s = (best[1] - best[0]) * 0.01
    dur = min(3.0, run_s)  # whole (shrunk) run, capped at 3 s; random offset only if the run is longer
    off = rng.uniform(0, run_s - dur)
    s0 = int((best[0] * 0.01 + off) * 16000)
    s1 = s0 + int(dur * 16000)
    seg = y[s0:s1]
    sdb = frame_db(seg)
    if sdb.max() >= floor + 8:
        return {"path": path, "ok": False}
    seg_rms = float(20 * np.log10(np.sqrt((seg.astype(np.float64) ** 2).mean()) + 1e-10))
    if seg_rms < -100:
        return {"path": path, "ok": False}
    return {"path": path, "ok": True, "start": s0, "end": s1, "run_s": round(run_s, 3), "floor_db": round(float(floor), 2),
            "speech_db": round(float(speech), 2), "seg_rms_dbfs": round(float(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-10)), 2),
            "seg_max_frame_db": round(float(sdb.max()), 2)}


def build_silence(raw: str, md: str, workers: int, n_out: int = 1000, per_spk: int = 8) -> None:
    ls_dir = os.path.join(raw, "librispeech", "extracted", "LibriSpeech", "train-clean-100")
    flacs = sorted(glob.glob(os.path.join(ls_dir, "*", "*", "*.flac")))
    with Pool(workers) as pool:
        res = pool.map(silence_candidate, [(p, SEED) for p in flacs], chunksize=32)
    ok = [r for r in res if r and r["ok"]]
    rng = random.Random(SEED)
    ok.sort(key=lambda r: rng.random() ** (1.0 / min(r["run_s"], 3.0)), reverse=True)  # weighted, no replacement
    out, per = [], collections.Counter()
    for r in ok:
        spk = os.path.basename(r["path"]).split("-")[0]
        if per[spk] >= per_spk:
            continue
        per[spk] += 1
        out.append(r)
        if len(out) >= n_out:
            break
    od = os.path.join(raw, "silence")
    os.makedirs(od, exist_ok=True)
    for old in glob.glob(os.path.join(od, "sil_*.wav")):
        os.remove(old)
    os.makedirs(md, exist_ok=True)
    with open(os.path.join(md, "silence.jsonl"), "w") as f:
        for k, r in enumerate(out):
            y, sr = sf.read(r["path"], dtype="int16", start=r["start"], stop=r["end"])
            uid = os.path.basename(r["path"])[:-5]
            dst = os.path.join(od, f"sil_{k:04d}.wav")
            sf.write(dst, y, 16000, subtype="PCM_16")
            f.write(json.dumps({"id": f"sil_{k:04d}", "path": os.path.relpath(dst, raw), "duration": round(len(y) / 16000, 3),
                                "source": f"librispeech/train-clean-100/{uid}.flac", "start_s": round(r["start"] / 16000, 3),
                                "end_s": round(r["end"] / 16000, 3), "rms_dbfs": r["seg_rms_dbfs"],
                                "utt_floor_db": r["floor_db"], "utt_speech_db": r["speech_db"],
                                "max_frame_db": r["seg_max_frame_db"]}) + "\n")
    print(f"[silence] {len(flacs)} utterances scanned, {len(out)} segments written", flush=True)


def colored(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n)
    if kind == "white":
        return w
    f = np.fft.rfftfreq(n, 1 / 16000)
    X = np.fft.rfft(w)
    f[0] = f[1]
    X = X / (np.sqrt(f) if kind == "pink" else f)   # pink: power ~ 1/f; brown: power ~ 1/f^2
    X[0] = 0
    return np.fft.irfft(X, n)


def build_noise(raw: str, md: str, n_out: int = 300) -> None:
    rng = np.random.default_rng(SEED)
    od = os.path.join(raw, "noise")
    os.makedirs(od, exist_ok=True)
    os.makedirs(md, exist_ok=True)
    kinds = ["white", "pink", "brown"]
    with open(os.path.join(md, "noise.jsonl"), "w") as f:
        for k in range(n_out):
            kind = kinds[k % 3]
            dur = float(rng.uniform(1.0, 5.0))
            level = float(rng.uniform(-70.0, -45.0))
            n = int(round(dur * 16000))
            x = colored(kind, n, rng)
            x = x / np.sqrt((x ** 2).mean()) * 10 ** (level / 20)
            q = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
            meas = 20 * np.log10(np.sqrt(((q / 32768.0) ** 2).mean()) + 1e-12)
            dst = os.path.join(od, f"noise_{k:04d}_{kind}.wav")
            sf.write(dst, q, 16000, subtype="PCM_16")
            f.write(json.dumps({"id": f"noise_{k:04d}", "path": os.path.relpath(dst, raw), "duration": round(n / 16000, 3),
                                "noise_type": kind, "target_rms_dbfs": round(level, 2), "rms_dbfs": round(float(meas), 2),
                                "seed": SEED}) + "\n")
    print(f"[noise] {n_out} clips written", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "unpack", "asr", "silence", "noise", "all-asr", "clotho-score",
                                    "clotho-verify", "clotho-write", "magpie"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--threshold", type=float, default=None, help="clotho-write: duplicate threshold on the waveform NCC")
    ap.add_argument("--workers", type=int, default=None,
                    help="processes (default: 24 for asr / silence, 16 for the clotho steps, 8 for unpack)")
    a = ap.parse_args()
    paths = from_args(a)
    raw, md = paths.ensure(paths.replay_raw), paths.ensure(paths.replay_manifests)
    t0 = time.time()
    if a.cmd == "extract":
        extract(raw)
    elif a.cmd == "unpack":
        unpack(raw, a.workers or 8)
    elif a.cmd in ("asr", "all-asr"):
        build_asr(raw, md, a.workers or 24)
    if a.cmd in ("silence", "all-asr"):
        build_silence(raw, md, a.workers or 24)
    if a.cmd in ("noise", "all-asr"):
        build_noise(raw, md)
    if a.cmd.startswith("clotho"):
        import prep_clotho

        mmau = os.path.join(paths.benchmarks, "general", "mmau", "test_mini.parquet")
        if a.cmd == "clotho-score":
            prep_clotho.score(raw, mmau, a.workers or 16)
        elif a.cmd == "clotho-verify":
            prep_clotho.verify(raw, mmau, a.workers or 16)
        else:
            if a.threshold is None:
                raise SystemExit("--threshold required")
            prep_clotho.write(raw, md, a.threshold)
    if a.cmd == "magpie":
        import prep_magpie

        prep_magpie.run(raw, md, os.path.join(paths.benchmarks, "general", "voicebench"))
    print(f"DONE ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
