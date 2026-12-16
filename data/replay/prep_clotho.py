"""Find Clotho clips that also appear in MMAU test-mini (audio duplicates) and write the Clotho manifest without them.

Used by ``prepare_manifests.py clotho-score | clotho-verify | clotho-write``.

Matching is a log-mel sliding normalised cross-correlation: both sides resampled to 16 kHz (scipy resample_poly),
64-band log-mel (100 ms window, 50 ms hop, 50-8000 Hz), per-band mean/variance normalisation per clip; for every
(MMAU clip, Clotho clip) pair the normalised cross-correlation (NCC, over the whole overlapping mel patch) is evaluated
at every time offset whose overlap is >= max(2 s, half the shorter clip); score = max over offsets. All pairs are
computed via FFT (bands summed in the frequency domain).

The mel score alone does not separate cleanly: clips with silent gaps or stationary textures reach mel-NCC 0.9+ against
many unrelated Clotho clips. So the mel matcher is the candidate generator, and each MMAU item's top-10 mel candidates
are verified at waveform level: 16 kHz waveform NCC on the overlap, searched +-150 ms (sample resolution) around the mel
lag. A copy of the same recording scores near 1; unrelated audio near 0. The duplicate threshold is set on this
waveform NCC.

Files (below <raw> = replay_raw):
  score    -> <raw>/work/clotho_mmau_scores.npz
  verify   -> <raw>/work/clotho_mmau_verify.json
  write    -> <manifests>/clotho.jsonl, clotho_excluded.jsonl
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import csv  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from math import gcd  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.fft import irfft, next_fast_len, rfft  # noqa: E402
from scipy.signal import fftconvolve, resample_poly  # noqa: E402

SR, NFFT, WIN, HOP, NMELS = 16000, 2048, 1600, 800, 64
MEL = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NMELS, fmin=50, fmax=8000)
WINDOW = np.hanning(WIN + 2)[1:-1]
MIN_OV_FRAMES = 40  # 2 s
TOPK = 10
SEARCH = 2400  # +-150 ms at 16 kHz
G = {}


def to16k(y: np.ndarray, sr: int) -> np.ndarray:
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g)
    return y.astype(np.float32)


def logmel(y: np.ndarray) -> np.ndarray:
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)))
    n = 1 + (len(y) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    fr = y[idx] * WINDOW
    spec = np.abs(np.fft.rfft(fr, n=NFFT, axis=1)) ** 2
    m = np.log10(spec @ MEL.T + 1e-10).T  # (bands, frames)
    m = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-5)
    return m.astype(np.float32)


def load_clotho_one(path: str):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    return logmel(to16k(y, sr))


def load_mmau(parquet: str):
    t = pq.read_table(parquet, columns=["context", "other_attributes"]).to_pylist()
    items = []
    for i, r in enumerate(t):
        oa = json.loads(r["other_attributes"])
        b = r["context"]["bytes"]
        items.append({"row": i, "id": oa["id"], "dataset": oa["dataset"], "task": oa["task"],
                      "md5": hashlib.md5(b).hexdigest(), "bytes": b})
    return items


def mmau_feat(b: bytes):
    y, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    return logmel(to16k(y, sr))


def score_one(qi: int):
    q = G["Q"][qi]
    B, Lq = q.shape
    N, CF, cc, ccc, Lc = G["N"], G["CF"], G["cc"], G["ccc"], G["Lc"]
    Lmax = cc.shape[1] - 1
    Qf = np.conj(rfft(q, N, axis=1)).T[:, :, None].astype(np.complex64)       # (F, B, 1)
    cross = np.matmul(CF, Qf)[:, :, 0].T                                         # (n, F)
    xc = irfft(cross, N, axis=1)                                                 # (n, N)
    tau = np.arange(-(Lq - 1), Lmax)
    sxy = xc[:, tau % N]                                                         # (n, T)
    i0 = np.maximum(0, -tau)[None, :]
    i1 = np.minimum(Lq, Lc[:, None] - tau[None, :])
    ov = i1 - i0
    minov = np.maximum(MIN_OV_FRAMES, 0.5 * np.minimum(Lq, Lc))[:, None]
    valid = ov >= minov
    i1c = np.clip(i1, 0, Lq)
    i0b = np.broadcast_to(i0, i1c.shape)
    fq = q.sum(0)
    cq = np.concatenate([[0.0], np.cumsum(fq, dtype=np.float64)])
    cqq = np.concatenate([[0.0], np.cumsum((q.astype(np.float64) ** 2).sum(0))])
    sx = cq[i1c] - cq[i0b]
    sxx = cqq[i1c] - cqq[i0b]
    j0 = np.clip(i0b + tau[None, :], 0, Lmax)
    j1 = np.clip(i1c + tau[None, :], 0, Lmax)
    rows = np.arange(len(Lc))[:, None]
    sy = cc[rows, j1] - cc[rows, j0]
    syy = ccc[rows, j1] - ccc[rows, j0]
    nb = np.maximum(ov, 1) * B
    num = sxy - sx * sy / nb
    den = np.sqrt(np.maximum(sxx - sx * sx / nb, 1e-9) * np.maximum(syy - sy * sy / nb, 1e-9))
    ncc = np.where(valid, num / den, -1.0)
    best = ncc.argmax(1)
    return qi, ncc[np.arange(len(Lc)), best].astype(np.float32), tau[best].astype(np.int32)


def clotho_files(raw: str) -> list:
    """(split, path relative to raw) of every Clotho development / evaluation clip, sorted."""
    out = []
    for split in ("development", "evaluation"):
        for p in sorted(glob.glob(os.path.join(raw, "clotho", "extracted", "audio", split, "*.wav"))):
            out.append((split, os.path.relpath(p, raw)))
    return out


def score(raw: str, mmau_parquet: str, workers: int) -> None:
    t0 = time.time()
    files = clotho_files(raw)
    print(f"[clotho] {len(files)} wav", flush=True)
    with Pool(workers) as pool:
        feats = pool.map(load_clotho_one, [os.path.join(raw, p) for _, p in files], chunksize=8)
    print(f"[clotho] features done ({time.time() - t0:.0f}s)", flush=True)
    mm = load_mmau(mmau_parquet)
    with Pool(workers) as pool:
        mf = pool.map(mmau_feat, [m["bytes"] for m in mm], chunksize=8)
    print(f"[mmau] {len(mm)} items ({time.time() - t0:.0f}s)", flush=True)
    Lc = np.array([f.shape[1] for f in feats])
    Lmax = int(Lc.max())
    Lqmax = max(f.shape[1] for f in mf)
    N = next_fast_len(Lqmax + Lmax - 1)
    n, B = len(feats), NMELS
    pad = np.zeros((n, B, Lmax), np.float32)
    for k, f in enumerate(feats):
        pad[k, :, :f.shape[1]] = f
    CF = rfft(pad, N, axis=2).astype(np.complex64)                 # (n, B, F)
    G["CF"] = np.ascontiguousarray(CF.transpose(2, 0, 1))          # (F, n, B)
    del CF
    fsum = pad.sum(1).astype(np.float64)
    fsq = (pad.astype(np.float64) ** 2).sum(1)
    G["cc"] = np.concatenate([np.zeros((n, 1)), np.cumsum(fsum, 1)], 1)
    G["ccc"] = np.concatenate([np.zeros((n, 1)), np.cumsum(fsq, 1)], 1)
    G["Lc"], G["N"], G["Q"] = Lc, N, mf
    print(f"[fft] N={N}, Clotho FFT {G['CF'].nbytes / 1e9:.2f} GB ({time.time() - t0:.0f}s)", flush=True)
    S = np.full((len(mm), n), -1.0, np.float32)
    LAG = np.zeros((len(mm), n), np.int32)
    with Pool(workers) as pool:
        for done, (qi, s, lag) in enumerate(pool.imap_unordered(score_one, range(len(mm)), chunksize=4)):
            S[qi], LAG[qi] = s, lag
            if done % 100 == 0:
                print(f"[score] {done}/{len(mm)} ({time.time() - t0:.0f}s)", flush=True)
    work = os.path.join(raw, "work")
    os.makedirs(work, exist_ok=True)
    np.savez_compressed(os.path.join(work, "clotho_mmau_scores.npz"), score=S, lag=LAG)
    print(f"[score] done ({time.time() - t0:.0f}s)", flush=True)


def wave_ncc(q: np.ndarray, c: np.ndarray, lag_frames: int) -> tuple:
    """Max waveform NCC over sample offsets within +-SEARCH of the mel lag (c index = q index + lag)."""
    lag = int(lag_frames) * HOP
    i0, i1 = max(0, -lag), min(len(q), len(c) - lag)
    if i1 - i0 < 2 * SR:
        return -1.0, 0, 0.0
    qs = q[i0:i1].astype(np.float64)
    qs = qs - qs.mean()
    a, b = i0 + lag - SEARCH, i1 + lag + SEARCH
    cs = np.pad(c[max(0, a):min(len(c), b)].astype(np.float64), (max(0, -a), max(0, b - len(c))))
    num = fftconvolve(cs, qs[::-1], mode="valid")
    n = len(qs)
    c1 = np.concatenate([[0.0], np.cumsum(cs)])
    c2 = np.concatenate([[0.0], np.cumsum(cs * cs)])
    var = (c2[n:] - c2[:-n]) - (c1[n:] - c1[:-n]) ** 2 / n
    ncc = num / np.sqrt(np.maximum(var, 1e-12) * max((qs * qs).sum(), 1e-12))
    k = int(np.argmax(ncc))
    return float(ncc[k]), k - SEARCH, (i1 - i0) / SR


def verify_one(args):
    raw, qi, b, cands = args
    y, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    q = to16k(y, sr)
    out = []
    for rel, lag in cands:
        yc, src = sf.read(os.path.join(raw, rel), dtype="float32", always_2d=False)
        c = to16k(yc, src)
        w, off, ov = wave_ncc(q, c, lag)
        out.append({"clotho": rel, "wave_ncc": round(w, 4), "offset_samples": off, "overlap_s": round(ov, 2)})
    return qi, out


def verify(raw: str, mmau_parquet: str, workers: int) -> None:
    t0 = time.time()
    work = os.path.join(raw, "work")
    d = np.load(os.path.join(work, "clotho_mmau_scores.npz"))
    S, LAG = d["score"], d["lag"]
    files = [p for _, p in clotho_files(raw)]
    mm = load_mmau(mmau_parquet)
    jobs = []
    for qi in range(len(mm)):
        order = np.argsort(-S[qi])[:TOPK]
        jobs.append((raw, qi, mm[qi]["bytes"], [(files[k], int(LAG[qi, k])) for k in order]))
    res = [None] * len(mm)
    with Pool(workers) as pool:
        for qi, out in pool.imap_unordered(verify_one, jobs, chunksize=4):
            order = np.argsort(-S[qi])[:TOPK]
            for o, k in zip(out, order):
                o["mel_ncc"] = round(float(S[qi, k]), 4)
                o["mel_lag_s"] = round(float(LAG[qi, k]) * HOP / SR, 2)
            m = mm[qi]
            res[qi] = {"row": m["row"], "id": m["id"], "dataset": m["dataset"], "task": m["task"], "cands": out}
    with open(os.path.join(work, "clotho_mmau_verify.json"), "w") as f:
        json.dump({"topk": TOPK, "search_samples": SEARCH, "items": res}, f, ensure_ascii=False, indent=1)
    print(f"[verify] done ({time.time() - t0:.0f}s)", flush=True)


def read_csv(path: str) -> list:
    raw = open(path, "rb").read()
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("latin-1")
    return list(csv.DictReader(io.StringIO(txt)))


def read_captions(raw: str, split: str) -> dict:
    rows = read_csv(os.path.join(raw, "clotho", "extracted", "Clotho", f"clotho_captions_{split}.csv"))
    return {r["file_name"]: [r[f"caption_{i}"] for i in range(1, 6)] for r in rows}


def read_meta(raw: str, split: str) -> dict:
    rows = read_csv(os.path.join(raw, "clotho", "extracted", "Clotho", f"clotho_metadata_{split}.csv"))
    return {r["file_name"]: r for r in rows}


def write(raw: str, manifests: str, threshold: float) -> None:
    ver = json.load(open(os.path.join(raw, "work", "clotho_mmau_verify.json")))["items"]
    files = [p for _, p in clotho_files(raw)]
    fidx = {p: k for k, p in enumerate(files)}
    excluded = {}
    for r in ver:
        for c in r["cands"]:
            if c["wave_ncc"] >= threshold:
                e = excluded.setdefault(fidx[c["clotho"]], {"matches": []})
                e["matches"].append({"mmau_row": r["row"], "mmau_id": r["id"], "mmau_dataset": r["dataset"],
                                     "mmau_task": r["task"], "wave_ncc": c["wave_ncc"], "mel_ncc": c["mel_ncc"],
                                     "lag_s": round(c["mel_lag_s"] + c["offset_samples"] / SR, 4),
                                     "overlap_s": c["overlap_s"]})
    os.makedirs(manifests, exist_ok=True)
    caps = {sp: read_captions(raw, sp) for sp in ("development", "evaluation")}
    meta = {sp: read_meta(raw, sp) for sp in ("development", "evaluation")}
    n_written = 0
    with open(os.path.join(manifests, "clotho.jsonl"), "w") as f, \
            open(os.path.join(manifests, "clotho_excluded.jsonl"), "w") as fx:
        for k, rel in enumerate(files):
            split = rel.replace("\\", "/").split("/")[-2]
            name = os.path.basename(rel)
            info = sf.info(os.path.join(raw, rel))
            mrow = meta[split].get(name, {})
            rec = {"id": f"clotho_{split[:3]}_{k:04d}", "path": rel, "duration": round(info.duration, 3), "split": split,
                   "captions": caps[split].get(name), "sound_id": mrow.get("sound_id"), "license": mrow.get("license")}
            if k in excluded:
                fx.write(json.dumps({**rec, "matches": excluded[k]["matches"]}, ensure_ascii=False) + "\n")
            else:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
    print(f"[write] threshold {threshold}: {len(files)} clips, {len(excluded)} excluded, {n_written} written", flush=True)
