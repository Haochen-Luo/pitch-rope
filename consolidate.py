#!/usr/bin/env python3
"""Consolidate the question switch of a finished Pitch-RoPE run into a linear read-out and install it as a new run.

Step 1 (done by training, label-free): the sparse question switch discovers, per training task, whether the relational
streams (gate_rel) and the absolute channels (gate_abs) are needed. It is read here as the mean gate of the run's own
head over that task's trained wordings (and over the replay prompts), thresholded at 0.5: the run's routing table.

Step 2: a linear read-out on the frozen base LLM's "what is asked" feature (``Q_META``) is fitted to reproduce that
table on the trained wordings and the replay prompts (BCE, Adam 400 steps, lr 1e-2, L2 1e-3, seed 0). Nothing is fitted
on the held wordings or on the paired pool; they are used to check the read-out on unseen sentence frames.

Step 3: the new run directory has the same LoRA (a link to the source run), the same fusion weights except the gate
head, which becomes ``Linear(d_llm, 2)`` on the question feature scaled by K = 50 so that the stretched sigmoid
saturates (gate exactly 0, or > 0.999). Its config gets ``question_switch.linear`` and ``question_switch.q_meta``.
The consolidated model is the one that is evaluated.

    python consolidate.py --run pitch_rope_7b [--out pitch_rope_7b_consolidated]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shutil

import torch
import torch.nn.functional as F

from pitch_rope import questions as Q
from pitch_rope.backbone import load_lm
from pitch_rope.fusion import build_fusion, gate_values
from pitch_rope.paths import from_args
from pitch_rope.question_switch import make_q_encoder

K = 50.0  # scale of the installed read-out
REL8 = ["interval", "contour", "same_diff", "transpose", "chord_quality", "dyad_simul", "chord_count", "prog_same"]
REL9 = REL8 + ["seq_count"]
NAME = ["note_pitch", "seq_pitches", "chord_pitches"]
OFF = ["timbre_same", "timbre_id", "rhythm_faster"]
EXTRA = {"empty prompt (spoken question)": "", "asr_en": "Transcribe the English audio into text without any punctuation marks.",
         "asr_zh": "请将这段中文语音转换为纯文本，去掉标点符号。"}


def fit(X, Y, steps: int = 400):
    torch.manual_seed(0)
    w = torch.zeros(X.shape[1], 2, requires_grad=True)
    b = torch.zeros(2, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w + b, Y) + 1e-3 * (w ** 2).sum()
        loss.backward()
        opt.step()
    return w.detach(), b.detach()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="name of the finished run below <root>/runs")
    ap.add_argument("--out", default="", help="name of the consolidated run (default: <run>_consolidated)")
    ap.add_argument("--root", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    paths = from_args(args)
    run_dir = paths.run(args.run)
    out_dir = paths.run(args.out or args.run + "_consolidated")
    dev = args.device
    cfg = json.load(open(os.path.join(run_dir, "fusion_config.json"), encoding="utf-8"))
    model_dir = paths.model(cfg["host_model"])
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = load_lm(model_dir, dev).eval()
    ENC = {False: make_q_encoder(model, tok, meta=False), True: make_q_encoder(model, tok, meta=True)}
    LN = lambda X: F.layer_norm(X.float(), (X.shape[-1],))  # noqa: E731
    T = list(Q.HELD)
    TR = {t: sorted(set().union(*[set(Q.train_pool({"task": t, "q": qi})) for qi in range(len(Q.QUESTIONS[t]))])) for t in T}
    rng = random.Random(0)
    PA = {t: rng.sample(sorted(set(Q.ab_pool(t))), 240) for t in Q.AB_TASKS}
    rp = torch.load(os.path.join(paths.replay_features, "train.pt"), weights_only=False, mmap=True)["items"]
    REP = collections.defaultdict(set)
    for it in rp:
        if it["kind"] != "text" and len(REP[it["cat"]]) < 150:
            REP[it["cat"]].add(it["prompt"])
    REP = {c: sorted(v) for c, v in REP.items()}
    print("trained wordings per task:", {t: len(v) for t, v in TR.items()}, "| replay prompts:", {c: len(v) for c, v in REP.items()}, flush=True)
    with torch.no_grad():
        FM = {k: {t: LN(ENC[True](qs)).cpu() for t, qs in grp.items()} for k, grp in (("tr", TR), ("held", Q.HELD), ("pair", PA), ("rep", REP))}
        FM["extra"] = {n: LN(ENC[True]([s])).cpu() for n, s in EXTRA.items()}

    sw = cfg["question_switch"]
    fusion = build_fusion(cfg).to(dev)
    sd = torch.load(os.path.join(run_dir, "fusion.pt"), map_location=dev)
    fusion.load_state_dict(sd)
    fusion.eval()
    own = ENC[bool(sw.get("q_meta"))]
    old = lambda qs: gate_values(fusion.question_switch(LN(own(qs)).to(dev)), hc_r=fusion.hc_r)[0].cpu()  # noqa: E731
    with torch.no_grad():
        G_tr = {t: old(TR[t]) for t in T}
        G_rep = {c: old(REP[c]) for c in REP}
    table = {t: [float(G_tr[t][:, j].mean() >= 0.5) for j in (0, 1)] for t in T}
    print("routing discovered on trained wordings, mean (gate_rel, gate_abs):",
          {t: [round(float(G_tr[t][:, j].mean()), 2) for j in (0, 1)] for t in T})
    print("on replay prompts:", {c: [round(float(G_rep[c][:, j].mean()), 3) for j in (0, 1)] for c in REP})
    X = torch.cat([FM["tr"][t] for t in T] + [FM["rep"][c] for c in REP])
    rep_t = {c: [float(G_rep[c][:, j].mean() >= 0.5) for j in (0, 1)] for c in REP}
    Y = torch.cat([torch.tensor(table[t]).repeat(len(TR[t]), 1) for t in T] + [torch.tensor(rep_t[c]).repeat(len(REP[c]), 1) for c in REP])
    w, b = fit(X, Y)

    rd = lambda Fm: ((Fm @ w + b) > 0).float()  # noqa: E731
    agree_tab = {t: round(float((rd(FM["tr"][t]) == torch.tensor(table[t])).all(1).float().mean()), 3) for t in T}
    H = {t: rd(FM["held"][t]).mean(0).tolist() for t in T}
    m = lambda ts, j: sum(H[t][j] for t in ts) / len(ts)  # noqa: E731
    learned = [t for t in REL8 if table[t][0] == 1.0]
    reprel = max(float(rd(FM["rep"][c])[:, 0].mean()) for c in REP)
    checks = [("relational (8) mean gate_rel >= 0.90", m(REL8, 0), m(REL8, 0) >= 0.90),
              ("every task routed open has held share >= 0.80 (count of those below)", float(sum(H[t][0] < 0.80 for t in learned)),
               all(H[t][0] >= 0.80 for t in learned) and len(learned) == 8),
              ("naming gate_abs > 0.70", m(NAME, 1), m(NAME, 1) > 0.70), ("timbre / rhythm gate_rel < 0.20", m(OFF, 0), m(OFF, 0) < 0.20),
              ("replay gate_rel < 0.05 (max over categories)", reprel, reprel < 0.05), ("relational gate_abs < 0.30", m(REL9, 1), m(REL9, 1) < 0.30),
              ("naming gate_rel > 0.80", m(NAME, 0), m(NAME, 0) > 0.80)]
    P = {t: float(rd(FM["pair"][t])[:, 0].mean()) for t in PA}
    line = {"same_diff": (">=", 0.95), "prog_same": (">=", 0.95), "timbre_same": ("<=", 0.10), "rhythm_faster": ("<=", 0.10)}
    for t, (op, thr) in line.items():
        checks.append((f"paired pool {t} open share {op} {thr}", P[t], P[t] >= thr if op == ">=" else P[t] <= thr))
    for n in EXTRA:
        v = float(rd(FM["extra"][n])[0, 0])
        checks.append((f"extra {n}: closed", v, v == 0.0))
    print("read-out = routing table on trained wordings (share):", {t: v for t, v in agree_tab.items() if v < 1.0} or "all 1.0")
    print("held wordings (gate_rel, gate_abs):", {t: [round(x, 2) for x in H[t]] for t in T})
    for nm, v, ok in checks:
        print("  %-70s %7.3f  %s" % (nm, v, "ok" if ok else "NOT MET"))
    ok = all(c[2] for c in checks)
    print("verdict:", "PASS" if ok else "FAIL")

    os.makedirs(os.path.join(run_dir, "consolidation"), exist_ok=True)
    torch.save({"w": w, "b": b, "table": table, "run": args.run}, os.path.join(run_dir, "consolidation", "readout.pt"))
    with open(os.path.join(run_dir, "consolidation", "checks.json"), "w", encoding="utf-8") as f:
        json.dump({"table": table, "held": H, "pool": P, "checks": [(a, c, bool(d)) for a, c, d in checks],
                   "verdict": "PASS" if ok else "FAIL"}, f, indent=1)

    # ---- install: same fusion weights except the gate head, which becomes the linear read-out
    ref = sd["dir_final"]
    for k in [k for k in sd if k.startswith("question_switch.")]:
        del sd[k]
    sd["question_switch.0.weight"] = (w.T * K).to(ref.dtype).contiguous()
    sd["question_switch.0.bias"] = (b * K).to(ref.dtype)
    cfg = json.loads(json.dumps(cfg))
    cfg["question_switch"].update(linear=True, q_meta=True)
    cfg["consolidated"] = {"from": args.run, "scale": K, "table": table}
    os.makedirs(out_dir, exist_ok=True)
    torch.save({k: v.cpu() for k, v in sd.items()}, os.path.join(out_dir, "fusion.pt"))
    with open(os.path.join(out_dir, "fusion_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    lora_dst = os.path.join(out_dir, "lora")
    if not os.path.exists(lora_dst):
        try:
            os.symlink(os.path.abspath(os.path.join(run_dir, "lora")), lora_dst)
        except OSError:  # no symlink permission: copy the adapter
            shutil.copytree(os.path.join(run_dir, "lora"), lora_dst)
    print("installed", out_dir)


if __name__ == "__main__":
    main()
