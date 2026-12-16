#!/usr/bin/env python3
"""Serve a Pitch-RoPE run (or the base model) to PitchBench's own client and run both PitchBench protocols.

    python eval/pitchbench.py serve      --run RUN --port 8101
    python eval/pitchbench.py evaluate   --run RUN [--protocol both|official|subset240]
    python eval/pitchbench.py make-subset --stratify c3=COLUMN --stratify c2=COLUMN ...

PitchBench (PyPI ``pitchbench==0.1.6``, installed in its own environment together with a fluidsynth library and the
FluidR3_GM soundfont) talks to a local model over HTTP: ``GET /health`` -> ``{"model", "checkpoint"}`` and
``POST /analyze/upload`` (multipart: file, prompt, max_new_tokens) -> ``{"result": text}``. The multi-audio,
probability and embedding endpoints answer 501, so PitchBench skips the experiments that need them. Prompts, sampling,
answer parsing and scoring stay PitchBench's own. Our side only answers: greedy decoding with a KV cache, capped at
``--max-new-cap`` new tokens, through the same feature path as training (``pitch_rope.runtime``).

Two protocols (``evaluate`` starts the server, runs them, stops the server):

  official   the tool's default sample, all tasks below, in <root>/data/benchmarks/PitchBench
             (F2 fails inside the benchmark; the 27 tasks that run are the ones reported)
  subset240  the 240-item head-to-head subset: tasks D6, C3, C2, D3, 60 items each, run with ``--sample-n 99999`` inside
             a directory that holds only the selected items (<root>/data/benchmarks/PitchBench_subset240)

``make-subset`` builds that directory from the official default items (local-only step, no model needed).
"""

from __future__ import annotations

import argparse
import email.parser
import email.policy
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pitch_rope.paths import from_args  # noqa: E402
from pitch_rope.synth import SR  # noqa: E402

OFFICIAL_TASKS = "a1 a2 a3 b1 b2 b3 b4 b5 c1 c2 c3 c4 d1 d2 d3 d4 d5 d6 d7a d8 e1 e2 e3 e4 e5 e6 f1 f2".split()
SUBSET_TASKS = "d6 c3 c2 d3".split()
SUBSET_SEED = 20261212
SUBSET_PER_TASK = 60
SUBSET_SAMPLE_N = "99999"
OFFICIAL_BENCHMARK = "PitchBench"
SUBSET_BENCHMARK = "PitchBench_subset240"
MODEL_NAME = "qwen2.5-omni-7b"


# ---------------------------------------------------------------- server
def parse_multipart(headers, body: bytes) -> dict:
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + headers["Content-Type"].encode() + b"\r\n\r\n" + body)
    out = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        out[name] = part.get_payload(decode=True)
    return out


def load_wave(data: bytes) -> np.ndarray:
    """Audio file bytes -> 16 kHz mono float32."""
    import librosa
    import soundfile as sf

    w, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    w = w.mean(1)
    if sr != SR:
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    return w.astype(np.float32)


class Handler(BaseHTTPRequestHandler):
    runtime = None  # set by serve()
    cap = 48
    checkpoint = "base"
    lock = Lock()

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *a):  # one log line per request
        sys.stderr.write("[server] " + (fmt % a) + "\n")

    def do_GET(self):
        if self.path.rstrip("/") == "/health":
            return self._json(200, {"model": MODEL_NAME, "checkpoint": self.checkpoint, "status": "ok"})
        return self._json(404, {"detail": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        if self.path.rstrip("/") != "/analyze/upload":
            return self._json(501, {"detail": f"{self.path} not supported by this server"})
        try:
            form = parse_multipart(self.headers, body)
            prompt = form["prompt"].decode("utf-8")
            req_max = int(form.get("max_new_tokens", b"64").decode() or 64)
            wave = load_wave(form["file"])
            with self.lock:
                text = self.runtime.answer(wave, prompt, min(req_max, self.cap))
            return self._json(200, {"result": text})
        except Exception as e:  # surfaced to PitchBench as HTTP 500 with the reason
            return self._json(500, {"detail": repr(e)[:500]})


def cmd_serve(args, paths) -> None:
    from pitch_rope.runtime import load_run

    Handler.runtime = load_run(paths, args.run, args.device)
    Handler.cap = args.max_new_cap
    Handler.checkpoint = args.run or "base"
    print(f"[server] {MODEL_NAME} ({Handler.checkpoint}) ready on port {args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


# ---------------------------------------------------------------- client
def wait_for_server(port: int, proc: subprocess.Popen, timeout: float) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"the server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(5)
    raise SystemExit(f"the server did not become ready within {timeout:.0f} s")


def run_client(args, paths, workdir: str, tasks, extra, name: str) -> None:
    binary = args.pitchbench_bin or os.environ.get("PITCHBENCH_BIN") or shutil.which("pitchbench")
    if not binary:
        raise SystemExit("pitchbench executable not found: pass --pitchbench-bin or set PITCHBENCH_BIN")
    env = dict(os.environ, PITCHBENCH_SF2=args.soundfont or paths.soundfont)
    lib = args.fluidsynth_lib or os.environ.get("PITCHBENCH_FLUIDSYNTH_LIB")
    if lib:
        env["LD_LIBRARY_PATH"] = lib + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [binary, "evaluate", *tasks, *extra, "--model", f"http://localhost:{args.port}", "--name", name]
    print("[pitchbench] " + " ".join(cmd) + f"   (in {workdir})", flush=True)
    subprocess.run(cmd, cwd=workdir, env=env, check=True)


def cmd_evaluate(args, paths) -> None:
    name = args.name or args.run or "base"
    official = args.official_dir or paths.benchmark(OFFICIAL_BENCHMARK)
    subset = args.subset_dir or paths.benchmark(SUBSET_BENCHMARK)
    todo = ["official", "subset240"] if args.protocol == "both" else [args.protocol]
    for d in (official if "official" in todo else None, subset if "subset240" in todo else None):
        if d and not os.path.isdir(d):
            raise SystemExit(f"benchmark directory not found: {d}")
    cmd = [sys.executable, os.path.abspath(__file__), "serve", "--root", paths.root, "--port", str(args.port),
           "--max-new-cap", str(args.max_new_cap), "--device", args.device]
    if args.run:
        cmd += ["--run", args.run]
    server = subprocess.Popen(cmd)
    try:
        wait_for_server(args.port, server, args.server_timeout)
        if "official" in todo:
            run_client(args, paths, official, OFFICIAL_TASKS, [], f"{name}_pitchbench_official")
        if "subset240" in todo:
            run_client(args, paths, subset, SUBSET_TASKS, ["--sample-n", SUBSET_SAMPLE_N], f"{name}_pitchbench_subset240")
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()


# ---------------------------------------------------------------- 240-item subset
def question_files(official: str, task: str):
    """_questions.parquet files of one task (directories pitchbench_<task>_* of the generated items)."""
    gen = os.path.join(official, "data", "generated")
    dirs = sorted(d for d in os.listdir(gen) if d.startswith(f"pitchbench_{task}_") or d == f"pitchbench_{task}")
    return [os.path.join(gen, d, "_questions.parquet") for d in dirs]


def balanced_pick(strata: dict, n: int, rng: np.random.Generator) -> list:
    """n row indices spread as evenly as possible over the strata (a stratum with too few rows gives all of them and
    its share goes to the others); remainders go to randomly chosen strata."""
    keys = sorted(strata, key=str)
    quota = {k: 0 for k in keys}
    left = n
    open_keys = list(keys)
    while left > 0 and open_keys:
        base, rem = divmod(left, len(open_keys))
        extra = set(rng.choice(len(open_keys), size=rem, replace=False).tolist()) if rem else set()
        for i, k in enumerate(open_keys):
            quota[k] = min(len(strata[k]), quota[k] + base + (i in extra))
        left = n - sum(quota.values())
        open_keys = [k for k in open_keys if quota[k] < len(strata[k])]
    picked = []
    for k in keys:
        picked += [strata[k][i] for i in sorted(rng.choice(len(strata[k]), size=quota[k], replace=False).tolist())]
    return picked


def cmd_make_subset(args, paths) -> None:
    import pandas as pd

    official = args.official_dir or paths.benchmark(OFFICIAL_BENCHMARK)
    subset = args.subset_dir or paths.benchmark(SUBSET_BENCHMARK)
    columns = dict(kv.split("=", 1) for kv in args.stratify)
    rng = np.random.default_rng(SUBSET_SEED)
    for task in SUBSET_TASKS:
        files = question_files(official, task)
        if not files:
            raise SystemExit(f"no generated items for task {task} below {official}: run the official protocol once first")
        frames = []
        for f in files:
            df = pd.read_parquet(f)
            df["_source"] = f
            frames.append(df)
        df = pd.concat(frames, ignore_index=True)
        if args.describe:
            print(task, len(df), list(df.columns))
            continue
        if task not in columns:
            raise SystemExit(f"--stratify {task}=<column[,column]> missing (the main variable of the task; see --describe)")
        cols = columns[task].split(",")
        strata: dict = {}
        for i, key in enumerate(zip(*[df[c].tolist() for c in cols])):
            strata.setdefault(key, []).append(i)
        chosen = balanced_pick(strata, args.per_task, rng)
        print(f"[subset] {task}: {len(df)} official items, {len(strata)} strata of {cols}, {len(chosen)} chosen", flush=True)
        for f in files:
            sel = df.iloc[[i for i in chosen if df["_source"].iat[i] == f]].drop(columns="_source")
            dst = os.path.join(subset, os.path.relpath(os.path.dirname(f), official))
            os.makedirs(dst, exist_ok=True)
            sel = sel.copy()
            sel["audio_path"] = [copy_audio(p, official, subset) for p in sel["audio_path"]]
            sel.to_parquet(os.path.join(dst, "_questions.parquet"))


def copy_audio(path: str, official: str, subset: str) -> str:
    """Copy one audio file to the same place below ``subset`` and return the audio path in the form it had."""
    absolute = os.path.isabs(path)
    src = path if absolute else os.path.join(official, path)
    if not os.path.exists(src):
        raise SystemExit(f"audio file not found: {src}")
    rel = os.path.relpath(os.path.abspath(src), os.path.abspath(official))
    if rel.startswith(os.pardir):
        raise SystemExit(f"audio file outside the benchmark directory: {src}")
    dst = os.path.join(subset, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return dst if absolute else rel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, serve_opts=True):
        p.add_argument("--root", default=None, help="repository data root (default: env PITCH_ROPE_ROOT)")
        if serve_opts:
            p.add_argument("--run", default=None, help="run name below <root>/runs; omit for the base model")
            p.add_argument("--port", type=int, default=8101)
            p.add_argument("--max-new-cap", type=int, default=48)
            p.add_argument("--device", default="cuda")

    p = sub.add_parser("serve", help="start the HTTP server for one run or the base model")
    common(p)
    p = sub.add_parser("evaluate", help="start the server, run the PitchBench protocols, stop the server")
    common(p)
    p.add_argument("--protocol", choices=["both", "official", "subset240"], default="both")
    p.add_argument("--name", default=None, help="result name prefix (default: the run name, or 'base')")
    p.add_argument("--official-dir", default=None, help=f"default: <root>/data/benchmarks/{OFFICIAL_BENCHMARK}")
    p.add_argument("--subset-dir", default=None, help=f"default: <root>/data/benchmarks/{SUBSET_BENCHMARK}")
    p.add_argument("--pitchbench-bin", default=None, help="pitchbench executable (default: env PITCHBENCH_BIN, then PATH)")
    p.add_argument("--fluidsynth-lib", default=None, help="directory with libfluidsynth (default: env PITCHBENCH_FLUIDSYNTH_LIB)")
    p.add_argument("--soundfont", default=None, help="FluidR3_GM.sf2 (default: the soundfont of the root layout)")
    p.add_argument("--server-timeout", type=float, default=900)
    p = sub.add_parser("make-subset", help="build the 240-item subset directory from the official default items")
    common(p, serve_opts=False)
    p.add_argument("--official-dir", default=None)
    p.add_argument("--subset-dir", default=None)
    p.add_argument("--per-task", type=int, default=SUBSET_PER_TASK)
    p.add_argument("--stratify", action="append", default=[], metavar="TASK=COLUMN[,COLUMN]",
                   help="column(s) of the task's question table that hold its main variable (c3: chord class, c2: interval, "
                        "d6: signed semitone count, d3: turns and step size)")
    p.add_argument("--describe", action="store_true", help="print the columns of each task's question table and exit")
    args = ap.parse_args()
    paths = from_args(args)
    {"serve": cmd_serve, "evaluate": cmd_evaluate, "make-subset": cmd_make_subset}[args.cmd](args, paths)


if __name__ == "__main__":
    main()
