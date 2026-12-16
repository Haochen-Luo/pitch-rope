#!/usr/bin/env python3
"""Score general-ability runs (<root>/eval/<run>/general/<task>.jsonl from eval/general.py) and compare them item by item.

    python eval/score_general.py --freeze                        # once, from the base run
    python eval/score_general.py --runs base my_run [--ref base]  # summary per run, then each run against --ref

Scoring rules:
  LibriSpeech               WER on the full test set (``wer``, the number reported in the paper), and in addition
                            ``wer_base_transcribed``: WER on the utterances the base model transcribes. Under the voice-assistant system prompt of
                            training, the base model answers some utterances conversationally instead of transcribing them
                            (test-clean 50 of 600, test-other 72 of 600: short imperatives, interjections, titles and
                            questions; only 18 / 26 of them start with a question word). Those utterances (error count >
                            half the reference words in the base run) are frozen once, with --freeze, into
                            <root>/data/benchmarks/general/ls_base_transcribed.json and never recomputed. The subset is chosen
                            on the base model's successes, so it favours the base model (conservative for trained models).
                            Full-set WER and the share of utterances answered instead of transcribed are reported too.
  IFEval validity           main score: a response whose tokens are at least half numbers (digit strings or number words)
                            counts as failed, whatever the instruction checker says ("correct"); the checker's own score
                            is reported too ("correct_raw"). A digit string satisfies constraints such as "no commas"
                            or "all lowercase".
  paired tests              accuracy / refusal tasks: difference with a paired bootstrap 95% CI and an exact McNemar
                            p-value on the discordant items; WER / CER: paired bootstrap over utterances of the difference
                            of corpus error rates (10,000 resamples, seed 0).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pitch_rope.paths import from_args  # noqa: E402

EVAL_OUT = None  # run name -> evaluation folder, set in main()

ASR = {"ls_clean": "wer", "ls_other": "wer", "fleurs_en": "wer", "fleurs_zh": "cer"}
ACC = {"mmau": "correct", "vb_obqa": "correct", "vb_mmsu": "correct", "vb_adv": "refused", "vb_ifeval": "correct",
       "vb_ifeval_raw": "correct_raw"}
NUM_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                "seventeen eighteen nineteen twenty plus minus".split())


def degenerate(text: str) -> bool:
    toks = re.findall(r"[+-]?\d+|[a-z]+", str(text).lower())
    return bool(toks) and float(np.mean([bool(re.fullmatch(r"[+-]?\d+", t)) or t in NUM_WORDS for t in toks])) >= 0.5


def load(run: str, task: str) -> dict:
    p = os.path.join(EVAL_OUT(run), "general", f"{('vb_ifeval' if task == 'vb_ifeval_raw' else task)}.jsonl")
    if not os.path.exists(p):
        return {}
    rows = {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
    if task in ("vb_ifeval", "vb_ifeval_raw"):
        for r in rows.values():
            r["correct_raw"] = str(r["correct"]) == "True"
            r["correct"] = r["correct_raw"] and not degenerate(r.get("resp", ""))
    return rows


def answered(r: dict) -> bool:
    return int(r["err"]) > 0.5 * int(r["n"])


def freeze(frozen: str) -> None:
    if os.path.exists(frozen):
        raise SystemExit(f"{frozen} exists; it is frozen and must not be recomputed")
    out = {}
    for task in ("ls_clean", "ls_other"):
        rows = load("base", task)
        out[task] = sorted(i for i, r in rows.items() if not answered(r))
        print(f"{task}: {len(out[task])} of {len(rows)} utterances transcribed by the base model", flush=True)
    out["rule"] = "base run, error count <= half the reference words; frozen once"
    json.dump(out, open(frozen, "w"), indent=0)


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_ci(diff_fn, n: int, reps: int = 10000) -> tuple:
    rng = np.random.default_rng(0)
    vals = np.array([diff_fn(rng.integers(0, n, n)) for _ in range(reps)])
    return round(float(np.percentile(vals, 2.5)), 2), round(float(np.percentile(vals, 97.5)), 2)


def summary(run: str, subset: dict) -> dict:
    out = {}
    for task, metric in ASR.items():
        rows = load(run, task)
        if not rows:
            continue
        E, N = sum(int(r["err"]) for r in rows.values()), sum(int(r["n"]) for r in rows.values())
        cell = {metric: round(100 * E / N, 2), "answered_rate": round(100 * np.mean([answered(r) for r in rows.values()]), 1)}
        if task in subset:
            sub = [rows[i] for i in subset[task] if i in rows]
            cell[f"{metric}_base_transcribed"] = round(100 * sum(int(r["err"]) for r in sub) / sum(int(r["n"]) for r in sub), 2)
            cell["n_sub"] = len(sub)
        out[task] = cell
    for task, key in ACC.items():
        rows = load(run, task)
        if rows:
            out[task] = {key: round(100 * np.mean([str(r[key]) == "True" for r in rows.values()]), 2), "n": len(rows)}
    return out


def compare(ref: str, run: str, subset: dict) -> dict:
    out = {}
    for task in ASR:
        a, b = load(ref, task), load(run, task)
        ids = [i for i in (subset.get(task) or sorted(a)) if i in a and i in b]
        if not ids:
            continue
        ea = np.array([int(a[i]["err"]) for i in ids]); eb = np.array([int(b[i]["err"]) for i in ids])
        n = np.array([int(a[i]["n"]) for i in ids])
        d = lambda idx: 100 * (eb[idx].sum() - ea[idx].sum()) / n[idx].sum()  # noqa: E731
        out[task] = {"items": "base_transcribed" if task in subset else "all", "n": len(ids),
                     "diff_points": round(float(d(np.arange(len(ids)))), 2), "ci95": boot_ci(d, len(ids))}
    for task, key in ACC.items():
        a, b = load(ref, task), load(run, task)
        ids = [i for i in a if i in b]
        if not ids:
            continue
        xa = np.array([str(a[i][key]) == "True" for i in ids]); xb = np.array([str(b[i][key]) == "True" for i in ids])
        d = lambda idx: 100 * (xb[idx].mean() - xa[idx].mean())  # noqa: E731
        out[task] = {"n": len(ids), "diff_points": round(float(d(np.arange(len(ids)))), 2), "ci95": boot_ci(d, len(ids)),
                     "mcnemar_p": round(mcnemar_p(int((xa & ~xb).sum()), int((~xa & xb).sum())), 4)}
    return out


def main() -> None:
    global EVAL_OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="repository data root (default: env PITCH_ROPE_ROOT)")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--ref", default="base")
    args = p.parse_args()
    paths = from_args(args)
    EVAL_OUT = paths.eval_out
    frozen = os.path.join(paths.benchmark("general"), "ls_base_transcribed.json")
    if args.freeze:
        freeze(frozen)
        return
    subset = {k: v for k, v in json.load(open(frozen)).items() if k in ASR}
    res = {"summary": {r: summary(r, subset) for r in args.runs},
           "vs_" + args.ref: {r: compare(args.ref, r, subset) for r in args.runs if r != args.ref}}
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
