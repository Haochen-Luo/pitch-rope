#!/usr/bin/env python3
"""Train the Pitch-RoPE model (method: pitch_rope) or the same-data SFT baseline (method: sft) on Qwen2.5-Omni-7B.

    python train.py --config configs/qwen25omni7b.yaml        # Pitch-RoPE
    python train.py --config configs/qwen25omni7b_sft.yaml    # same data, plain LoRA post-training

Both methods train the same LoRA on the language model (rank 16, alpha 32, all attention and MLP projections) on the
same data: the synthetic pitch tasks, the counting / note-naming tasks, and replay of the base model's own answers on
speech, sound and text (30 % of every batch, self-distillation). The Pitch-RoPE run adds the dual-stream fusion module
and its question switch (see pitch_rope/fusion.py, pitch_rope/question_switch.py).

Loss: answer-token cross-entropy averaged within each sample, then over the batch (replay answers are much longer than
pitch answers); on replay answers a forward KL(p_base || p_model) at temperature tau, weight lambda * tau^2; on the
relational pitch items a second, "scrubbed" branch (host audio tokens replaced by their per-frame norm times the mean
direction, so only the injected streams can carry pitch) with cross-entropy and KL(scrubbed || intact); for note-naming
items the scrubbed branch is also run with the absolute channels on. Relational items additionally get a
counterfactual absolute channel (the pitches of an independent item of the same task), so the absolute channel is
statistically independent of every relational answer.

Two stages inside one run for the question switch: see pitch_rope/question_switch.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from pitch_rope import prompts as P
from pitch_rope import questions as Q
from pitch_rope.backbone import llm_width, load_lm
from pitch_rope.fusion import DualFusion, build_fusion, cf_donor, cf_repitch, field_track
from pitch_rope.paths import from_args
from pitch_rope.question_switch import gate_readout, make_q_encoder, readout_groups

NUM_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve plus minus".split())


# --------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------
def head_digest(path: str) -> str:
    import hashlib

    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_split(path: str, host: str, head_sha: str) -> P.Split:
    """A pitch-task file, checked against this run's host model and salience head."""
    s = P.Split(path)
    for key, want in (("host_model", host), ("salience_head_sha256", head_sha)):
        if s.d.get(key) != want:
            raise SystemExit(f"{path}: {key} {s.d.get(key)!r} != {want!r}")
    return s


class ConcatSplit:
    """The pitch training split followed by the extra tasks; indices >= len(a) address b."""

    def __init__(self, a, b):
        self.a, self.b, self.n_a = a, b, len(a)
        self.items = a.items + b.items
        self.d = a.d  # set_scrub_dirs reads the first 2,000 items of the original split

    def __len__(self):
        return len(self.items)

    def batch(self, idx) -> Dict:
        out = {"items": [], **{k: [] for k in P.Split.KEYS}}
        for i in idx:
            s, j = (self.a, i) if i < self.n_a else (self.b, i - self.n_a)
            out["items"].append(s.items[j])
            for k in P.Split.KEYS:
                out[k].append(s.d[k][j])
        return out


class ReplaySplit:
    """data/replay/features/{train,dev}.pt: items (kind, cat, lang, prompt, target_ids, kl, n_audio_tokens, ...) and
    per-item tensors (None for text-only items)."""

    KEYS = P.Split.KEYS

    def __init__(self, path: str):
        d = torch.load(path, weights_only=False, mmap=True)
        self.items, self.d = d["items"], d

    def __len__(self):
        return len(self.items)

    def batch(self, idx) -> Dict:
        return {"items": [self.items[i] for i in idx], **{k: [self.d[k][i] for i in idx] for k in self.KEYS}}


class ReplayPrompts:
    def __init__(self, pb: P.PromptBuilder):
        self.pb = pb
        self.pre_text = pb.tok(pb.user_open, add_special_tokens=False).input_ids

    def prompt(self, it: Dict) -> List[int]:
        pb = self.pb
        if it["kind"] == "text":
            return self.pre_text + pb.tok(it["prompt"] + pb.tail, add_special_tokens=False).input_ids
        return pb.pre + [pb.audio_id] * it["n_audio_tokens"] + pb.tok(pb.post + it["prompt"] + pb.tail, add_special_tokens=False).input_ids

    def answer(self, it: Dict) -> List[int]:
        return list(it["target_ids"]) + [self.pb.im_end]


def assemble_text(model, pb, seqs: List[List[int]], device: str, labels: List[List[int]] = None):
    B, L = len(seqs), max(len(s) for s in seqs)
    pad = pb.tok.pad_token_id if pb.tok.pad_token_id is not None else pb.im_end
    ids = torch.full((B, L), pad, dtype=torch.long)
    am = torch.zeros(B, L, dtype=torch.long)
    lab = torch.full((B, L), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        am[i, :len(s)] = 1
        if labels is not None:
            lab[i, :len(s)] = torch.tensor(labels[i])
    ids, am, lab = ids.to(device), am.to(device), lab.to(device)
    return ids, am, model.get_input_embeddings()(ids), lab


def answer_logits(model, ids, am, emb, fam, lab):
    """Logits at the positions that predict answer tokens: ([N, V] bf16, row index [N], target ids [N])."""
    kw = dict(input_ids=ids, inputs_embeds=emb, attention_mask=am)
    if fam is not None:
        kw["feature_attention_mask"] = fam
    logits = model(**kw).logits
    sel = lab[:, 1:] != -100
    rows = sel.nonzero()[:, 0]
    return logits[:, :-1][sel], rows, lab[:, 1:][sel]


def chunk_by_tokens(lengths: List[int], budget: int) -> List[List[int]]:
    """Indices grouped (sorted by length) so that n_items * max_len <= budget per group (at least one item each)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur, cur_max = [], [], 0
    for i in order:
        m = max(cur_max, lengths[i])
        if cur and m * (len(cur) + 1) > budget:
            out.append(cur)
            cur, m = [], lengths[i]
        cur.append(i)
        cur_max = m
    if cur:
        out.append(cur)
    return out


def per_sample_mean(x: torch.Tensor, rows: torch.Tensor, n: int) -> torch.Tensor:
    s = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, rows, x)
    c = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, rows, torch.ones_like(x))
    return s / c.clamp(min=1)


def kl_tokens(student: torch.Tensor, teacher: torch.Tensor, tau: float) -> torch.Tensor:
    """Forward KL(p_teacher || p_student) per token at temperature tau; inputs [N, V] logits."""
    lt = F.log_softmax(teacher.float() / tau, -1)
    ls = F.log_softmax(student.float() / tau, -1)
    return (lt.exp() * (lt - ls)).sum(-1)


# --------------------------------------------------------------------------------------------------
# Monitors (held-out replay: KL to the base model, WER, digit-string share)
# --------------------------------------------------------------------------------------------------
def digit_dominated(text: str) -> bool:
    toks = re.findall(r"[+-]?\d+|[a-z]+|[一-鿿]", text.lower())  # each CJK character counts as one token
    if not toks:
        return False
    return np.mean([bool(re.fullmatch(r"[+-]?\d+", t)) or t in NUM_WORDS for t in toks]) >= 0.5


@torch.no_grad()
def greedy(model, pb, prompt_ids: List[int], audio, mel_len, max_new: int, device: str) -> str:
    if audio is not None:
        ids, am, emb, fam, _ = P.assemble(model, pb, [prompt_ids], audio, [mel_len], device)
        out = model(input_ids=ids, inputs_embeds=emb, attention_mask=am, feature_attention_mask=fam, use_cache=True)
    else:
        ids, am, emb, _ = assemble_text(model, pb, [prompt_ids], device)
        out = model(input_ids=ids, inputs_embeds=emb, attention_mask=am, use_cache=True)
    gen = []
    for _ in range(max_new):
        t = int(out.logits[0, -1].float().argmax())
        if t == pb.im_end:
            break
        gen.append(t)
        nid = torch.tensor([[t]], device=device)
        out = model(input_ids=nid, inputs_embeds=model.get_input_embeddings()(nid), cache=out.cache, use_cache=True)
    return pb.tok.decode(gen)


def wer(ref: str, hyp: str) -> tuple:
    r = re.sub(r"[^a-z0-9' ]", " ", ref.lower()).split()
    h = re.sub(r"[^a-z0-9' ]", " ", hyp.lower()).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


@torch.no_grad()
def monitor(model, fusion, pb, rp: ReplayPrompts, dev: ReplaySplit, device: str, tau: float, n_each: int = 32) -> Dict:
    """KL to the base model (teacher forcing, tau = 1 and tau), dev-clean ASR WER and digit-string share, spoken-question
    digit-string share."""
    model.eval()
    fusion.eval()
    out: Dict = {}
    kinds: Dict[str, List[int]] = {}
    for i, it in enumerate(dev.items):
        kinds.setdefault(it["cat"], []).append(i)
    kl1, klt = {}, {}
    for cat, idx in kinds.items():
        if cat in ("asr_devclean",):
            continue
        for j in idx[:n_each]:
            it, b = dev.items[j], dev.batch([j])
            pr, an = rp.prompt(it), rp.answer(it)
            lab = [[-100] * len(pr) + an]
            if it["kind"] == "text":
                ids, am, emb, lab_t = assemble_text(model, pb, [pr + an], device, lab)
                s_lg, _, _ = answer_logits(model, ids, am, emb, None, lab_t)
                with model.disable_adapter():
                    t_lg, _, _ = answer_logits(model, ids, am, emb, None, lab_t)
            else:
                audio = [a.to(torch.bfloat16) for a in fusion(b, device)]
                ids, am, emb, fam, lab_t = P.assemble(model, pb, [pr + an], audio, b["mel_len"], device, lab)
                s_lg, _, _ = answer_logits(model, ids, am, emb, fam, lab_t)
                raw = [e.to(device).to(torch.bfloat16) for e in b["enc_final"]]
                ids, am, emb, fam, lab_t = P.assemble(model, pb, [pr + an], raw, b["mel_len"], device, lab)
                with model.disable_adapter():
                    t_lg, _, _ = answer_logits(model, ids, am, emb, fam, lab_t)
            kl1.setdefault(cat, []).append(float(kl_tokens(s_lg, t_lg, 1.0).mean()))
            klt.setdefault(cat, []).append(float(kl_tokens(s_lg, t_lg, tau).mean()))
    out["kl_base_tau1"] = {c: round(float(np.mean(v)), 4) for c, v in kl1.items()}
    out["kl_base_tau"] = {c: round(float(np.mean(v)), 4) for c, v in klt.items()}
    E = N = digits = 0
    asr = kinds.get("asr_devclean", [])[:n_each]
    for j in asr:
        it, b = dev.items[j], dev.batch([j])
        audio = [a.to(torch.bfloat16) for a in fusion(b, device)]
        text = greedy(model, pb, rp.prompt(it), audio, b["mel_len"][0], 120, device)
        e, n = wer(it["ref"], text)
        E, N, digits = E + e, N + n, digits + digit_dominated(text)
    if asr:
        out["devclean_wer"] = round(100 * E / max(1, N), 2)
        out["devclean_digit_share"] = round(digits / len(asr), 3)
    for cat in ("spoken_qa_en", "spoken_qa_zh"):
        idx = kinds.get(cat, [])[:n_each]
        dd = []
        for j in idx:
            it, b = dev.items[j], dev.batch([j])
            audio = [a.to(torch.bfloat16) for a in fusion(b, device)]
            dd.append(digit_dominated(greedy(model, pb, rp.prompt(it), audio, b["mel_len"][0], 48, device)))
        if dd:
            out[f"{cat}_digit_share"] = round(float(np.mean(dd)), 3)
    model.train()
    fusion.train()
    return out


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------
def load_config(path: str, overrides: List[str]) -> Dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for o in overrides:  # dotted.key=value (value parsed as YAML)
        k, v = o.split("=", 1)
        d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(v)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", default=None, help="root directory (default: `root:` of the config, else $PITCH_ROPE_ROOT)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value, e.g. seed=1")
    ap.add_argument("--cudnn-sdp", action="store_true", help="allow the cuDNN SDPA backend (off by default: it crashed and gave NaN grads)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    paths = from_args(args, cfg)
    sft = cfg["method"] == "sft"
    if cfg["method"] not in ("pitch_rope", "sft"):
        raise SystemExit("method must be pitch_rope or sft")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    seed, total, bs = int(cfg["seed"]), int(cfg["steps"]), int(cfg["batch_size"])
    torch.manual_seed(seed)
    if not args.cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
    device = "cuda"
    model_dir = paths.model(cfg.get("model", "Qwen2.5-Omni-7B"))
    host = os.path.basename(model_dir.rstrip("/\\"))
    out_dir = paths.ensure(paths.run(cfg["run_name"]))
    log = open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8")

    def emit(rec: Dict):
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    lr, rcfg, fcfg, qcfg = cfg["lr"], cfg["replay"], cfg.get("fusion", {}), cfg.get("question_switch", {})
    replay_on = float(rcfg["p"]) > 0
    head_sha = head_digest(paths.salience_head)

    # ---- run configuration (read back by consolidate.py and the evaluation scripts)
    fcfg_json = {"method": cfg["method"], "host_model": host, "d_llm": llm_width(model_dir), "inj_scale": 1.0,
                 "salience_head_sha256": head_sha}
    if not sft:
        fcfg_json["rho"] = float(fcfg["rho"])
        fcfg_json["question_switch"] = {"hidden": int(qcfg["hidden"]), "dropout": float(qcfg["dropout"]), "bias": float(qcfg["bias"]),
                                        "hc_r": float(qcfg["hc_r"]), "linear": False, "q_meta": False}
        if fcfg["inj_scale"] == "rms":  # mean per-dimension RMS of the host's audio tokens (first 2,000 training items)
            encs = torch.load(os.path.join(paths.pitch_tasks, "train.pt"), weights_only=False, mmap=True)["enc_final"][:2000]
            fcfg_json["inj_scale"] = round(float(np.mean([float(e.float().pow(2).mean().sqrt()) for e in encs])), 4)
        else:
            fcfg_json["inj_scale"] = float(fcfg["inj_scale"])
    with open(os.path.join(out_dir, "fusion_config.json"), "w", encoding="utf-8") as f:
        json.dump(fcfg_json, f, indent=1)

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = load_lm(model_dir, device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    pb = P.PromptBuilder(tok)
    rp = ReplayPrompts(pb)
    fusion = build_fusion(fcfg_json).to(device)
    fused = isinstance(fusion, DualFusion)
    ex_dir = paths.extra_tasks
    eval_splits = P.EVAL_SPLITS + [s for s in ("long_gap",) if os.path.exists(os.path.join(paths.pitch_tasks, f"{s}.pt"))]
    ld = lambda d, s: load_split(os.path.join(d, f"{s}.pt"), host, head_sha)  # noqa: E731
    splits = {s: ld(paths.pitch_tasks, s) for s in ["val"] + eval_splits}
    extra_eval = {s: ld(ex_dir, s) for s in ("val", "eval_iid", "eval_octave", "eval_timbre") if os.path.exists(os.path.join(ex_dir, f"{s}.pt"))}
    dev_dyads = ld(ex_dir, "dev_dyads")
    rdev = ReplaySplit(os.path.join(paths.replay_features, "dev.pt"))
    rtrain = ReplaySplit(os.path.join(paths.replay_features, "train.pt")) if replay_on else None
    for name, d in (("replay dev", rdev.d), ("replay train", rtrain.d if rtrain else {})):
        if d and (d.get("host_model") != host or d.get("salience_head_sha256") != head_sha):
            raise SystemExit(f"{name} was featurised with another host model or salience head")
    emit({"event": "start", "config": cfg, "fusion_config": fcfg_json, "steps": total,
          "fusion_params": sum(q.numel() for q in fusion.parameters())})

    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=P.LORA_PATTERN))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if fused:
        fusion.q_encoder = make_q_encoder(model, tok, meta=False)
    l1_rel, l1_abs = (float(x) for x in qcfg.get("sparsity", [0.1, 0.05]))
    rng_q = np.random.default_rng(seed + 991)  # wording draws and the abs-scrub coin: the data order is untouched
    train = ld(paths.pitch_tasks, "train")
    if fused:
        fusion.set_scrub_dirs(train)
    n_orig = len(train)
    extra = ld(ex_dir, "train")
    train = ConcatSplit(train, extra)
    emit({"event": "extra_tasks", "n": len(extra), "p": cfg["extra_tasks"]["p"],
          "tasks": {t: sum(it["task"] == t for it in extra.items) for t in sorted({it["task"] for it in extra.items})}})
    extra_p = float(cfg["extra_tasks"]["p"])
    rng = np.random.default_rng(seed)
    mix = {k: float(v) for k, v in rcfg["mix"].items()}
    by_cat: Dict[str, List[int]] = {}
    if rtrain is not None:
        for i, it in enumerate(rtrain.items):
            by_cat.setdefault(it["cat"], []).append(i)
        missing = [c for c in mix if c not in by_cat]
        if missing:
            raise SystemExit(f"replay categories without data: {missing}")
        emit({"event": "replay", "n": {c: len(v) for c, v in by_cat.items()}, "mix": mix})
    cats = list(mix)
    cat_p = np.array([mix[c] for c in cats]) / sum(mix.values())
    cat_order = {c: [] for c in cats}

    def next_replay(c: str) -> int:
        if not cat_order[c]:
            cat_order[c] = list(rng.permutation(by_cat[c]))
        return int(cat_order[c].pop())

    gate_ids = {id(q) for q in (fusion.gate_params() if fused else [])}
    groups = [{"params": [q for q in model.parameters() if q.requires_grad], "lr": lr["lora"], "weight_decay": 0.0}]
    sw_ids = {id(q) for q in fusion.question_switch.parameters()} if fused else set()
    new = [q for q in fusion.parameters() if id(q) not in gate_ids and id(q) not in sw_ids]
    if new:
        groups.append({"params": new, "lr": lr["new"], "weight_decay": 0.01})
    if gate_ids:
        groups.append({"params": fusion.gate_params(), "lr": lr["gate"], "weight_decay": 0.0})
    if sw_ids:
        groups.append({"params": list(fusion.question_switch.parameters()), "lr": lr["switch"], "weight_decay": float(qcfg["weight_decay"])})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))
    base_lrs = [g["lr"] for g in groups]
    emit({"event": "train_setup", "steps": total, "n_train": len(train), "replay": replay_on,
          "lora_params": sum(q.numel() for q in groups[0]["params"]), "torch": torch.__version__})
    rel_tasks = P.REL_TASKS + P.CHORD_REL_TASKS
    tau, lam, warmup = float(cfg["loss"]["replay_kl_tau"]), float(cfg["loss"]["replay_kl_lambda"]), int(cfg["warmup"])
    log_every, eval_bs, chunk_tokens = int(cfg["log_every"]), int(cfg["eval_batch_size"]), int(cfg["chunk_tokens"])
    acc = {k: [] for k in ("loss", "ce_pitch", "ce_replay", "kl_replay", "ce_scrub", "kl_scrub", "gn", "ratio_pitch",
                           "ratio_replay_audio", "gate_pitch", "gate_replay_audio", "gabs_pitch", "gabs_replay_audio",
                           "ce_abs_scrub")}
    torch.cuda.reset_peak_memory_stats()
    nan_skips, step, t0 = 0, 0, time.time()
    order, pos = rng.permutation(n_orig), 0
    extra_order, extra_pos = rng.permutation(len(train) - n_orig) + n_orig, 0
    # questions whose answer is invariant to transposition are trained with a counterfactual absolute channel: the 8
    # relational tasks, and seq_count (a count of notes does not depend on their pitch either)
    inv_tasks = rel_tasks + ("seq_count",)
    cf_p = float(fcfg.get("counterfactual_height_p", 0.0))
    rng_cf = np.random.default_rng(seed + 777)
    donors: Dict[str, List[int]] = {}
    if fused and cf_p > 0:
        for i, it in enumerate(train.items):
            if it["task"] in inv_tasks:
                donors.setdefault(it["task"], []).append(i)
        emit({"event": "counterfactual_height", "p": cf_p, "donors": {t: len(v) for t, v in donors.items()}})

    def mono_track(sal, vp):
        """The monophonic track the fusion module reads for this item: the dominant peak of the salience field."""
        return field_track(sal.float(), vp.float())

    def save(tag: str):
        model.save_pretrained(os.path.join(out_dir, f"lora{tag}"))
        torch.save(fusion.state_dict(), os.path.join(out_dir, f"fusion{tag}.pt"))

    stage2_at = int(qcfg.get("stage2_at", 0)) if fused else 0
    sw_gi = None
    if stage2_at:
        if not 0 < stage2_at < total:
            raise SystemExit("question_switch.stage2_at must be in (0, steps)")
        sw_gi = next(i for i, g in enumerate(opt.param_groups) if id(g["params"][0]) in sw_ids)

    def stage2_reset():
        """Start of stage 2: keep a copy of the stage-1 weights, then give the question switch a fresh start
        (default-initialised first layer, last layer zero, bias ``bias``) and clear its optimiser state."""
        save("_pre_sparse")
        with torch.no_grad():
            for m in fusion.question_switch:
                if isinstance(m, nn.Linear):
                    m.reset_parameters()
            fusion.question_switch[-1].weight.zero_()
            fusion.question_switch[-1].bias.fill_(float(qcfg["bias"]))
        for q in fusion.question_switch.parameters():
            opt.state.pop(q, None)
        emit({"event": "switch_stage2", "step": step, "saved": "lora_pre_sparse / fusion_pre_sparse.pt"})

    while step < total:
        lr_scale = min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total))))
        for g, base in zip(opt.param_groups, base_lrs):
            g["lr"] = base * lr_scale
        n_rep = int(rng.binomial(bs, float(rcfg["p"]))) if replay_on else 0
        pitch_idx = []
        for _ in range(bs - n_rep):
            if rng.random() < extra_p:
                if extra_pos >= len(extra_order):
                    extra_order, extra_pos = rng.permutation(len(train) - n_orig) + n_orig, 0
                pitch_idx.append(int(extra_order[extra_pos]))
                extra_pos += 1
                continue
            if pos >= len(order):
                order, pos = rng.permutation(n_orig), 0
            pitch_idx.append(int(order[pos]))
            pos += 1
        rep_idx = [next_replay(str(rng.choice(cats, p=cat_p))) for _ in range(n_rep)]
        n_all = len(pitch_idx) + len(rep_idx)
        pbatch = train.batch(pitch_idx)
        # one wording per item for this step, shared by all of its branches
        pbatch["items"] = [dict(it, q_text=Q.sample(it, rng_q)) for it in pbatch["items"]]
        l1_scale = 0.0
        if fused:
            fusion.q_sample = True  # hard gates are sampled in this step's training forwards only (off again before logging)
            l1_scale = 1.0
            if stage2_at:
                if step < stage2_at:
                    l1_scale, fusion.q_sample = 0.0, False
                else:
                    if step == stage2_at:
                        stage2_reset()
                    s2 = step - stage2_at
                    opt.param_groups[sw_gi]["lr"] = base_lrs[sw_gi] * min(1.0, (s2 + 1) / warmup) * (
                        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s2 / max(1, total - stage2_at)))))
        rbatch = rtrain.batch(rep_idx) if rep_idx else None
        r_audio = [k for k, it in enumerate(rbatch["items"]) if it["kind"] != "text"] if rbatch else []
        r_text = [k for k, it in enumerate(rbatch["items"]) if it["kind"] == "text"] if rbatch else []
        loss_total = 0.0

        # (1) scrubbed branch on the relational pitch items; per-item detached targets
        target_s: Dict[int, torch.Tensor] = {}
        rel = [i for i, it in enumerate(pbatch["items"]) if it["task"] in rel_tasks] if fused else []
        if rel:
            sb = train.batch([pitch_idx[i] for i in rel])
            sb["items"] = [pbatch["items"][i] for i in rel]  # the same items, with this step's wording
            seqs, labs = [], []
            for it in sb["items"]:
                pr, an = pb.prompt(it), pb.answer(it)
                seqs.append(pr + an)
                labs.append([-100] * len(pr) + an)
            mpi = [it["task"] in P.REL_TASKS for it in sb["items"]] if fcfg.get("scrub_mutes_poly_on_melodic") else None
            ids, am, emb, fam, lab = P.assemble(model, pb, seqs, fusion(sb, device, scrub=True, mute_poly_items=mpi),
                                                sb["mel_len"], device, labs)
            lg, rows, tgt = answer_logits(model, ids, am, emb, fam, lab)
            ce_s = per_sample_mean(F.cross_entropy(lg.float(), tgt, reduction="none"), rows, len(rel))
            loss_s = ce_s.sum() / n_all
            loss_s.backward()
            loss_total += loss_s.item()
            lp = F.log_softmax(lg.detach().float(), -1)
            for j, i in enumerate(rel):
                target_s[i] = lp[rows == j]
            acc["ce_scrub"].append(float(ce_s.mean()))
            del lg, lp

        # (1b) note-naming / register items with the host scrubbed and the absolute channels on. Without it a question
        # the host can partly answer on our own clips (single-note names) gives gate_abs no reason to open.
        abs_p = float(fcfg.get("abs_scrub_p", 0.0))
        ab_i = [i for i, it in enumerate(pbatch["items"]) if it["task"] in Q.ABS_TASKS and rng_q.random() < abs_p] \
            if (fused and abs_p > 0) else []
        if ab_i:
            sb = train.batch([pitch_idx[i] for i in ab_i])
            sb["items"] = [pbatch["items"][i] for i in ab_i]
            seqs, labs = [], []
            for it in sb["items"]:
                pr, an = pb.prompt(it), pb.answer(it)
                seqs.append(pr + an)
                labs.append([-100] * len(pr) + an)
            ids, am, emb, fam, lab = P.assemble(model, pb, seqs, fusion(sb, device, scrub=True, scrub_keep_abs=True),
                                                sb["mel_len"], device, labs)
            lg, rows, tgt = answer_logits(model, ids, am, emb, fam, lab)
            ce_a = per_sample_mean(F.cross_entropy(lg.float(), tgt, reduction="none"), rows, len(ab_i))
            loss_a = ce_a.sum() / n_all
            loss_a.backward()
            loss_total += loss_a.item()
            acc["ce_abs_scrub"].append(float(ce_a.mean()))
            del lg

        # (2) teacher logits per replay item whose target is the base output (LoRA off, no injection), chunked
        t_logits: Dict[tuple, torch.Tensor] = {}
        kl_a = [k for k in r_audio if rbatch["items"][k]["kl"]]
        kl_t = [k for k in r_text if rbatch["items"][k]["kl"]]
        with torch.no_grad(), model.disable_adapter():
            for kind, ks in (("a", kl_a), ("t", kl_t)):
                if not ks:
                    continue
                tseq = [rp.prompt(rbatch["items"][k]) for k in ks]
                tans = [rp.answer(rbatch["items"][k]) for k in ks]
                for ch in chunk_by_tokens([len(a) + len(b) for a, b in zip(tseq, tans)], chunk_tokens):
                    seqs = [tseq[c] + tans[c] for c in ch]
                    labs = [[-100] * len(tseq[c]) + tans[c] for c in ch]
                    if kind == "a":
                        raw = [rbatch["enc_final"][ks[c]].to(device).to(torch.bfloat16) for c in ch]
                        ids, am, emb, fam, lab = P.assemble(model, pb, seqs, raw, [rbatch["mel_len"][ks[c]] for c in ch],
                                                            device, labs)
                    else:
                        ids, am, emb, lab = assemble_text(model, pb, seqs, device, labs)
                        fam = None
                    lg_t, rows_t, _ = answer_logits(model, ids, am, emb, fam, lab)
                    for j, c in enumerate(ch):
                        t_logits[(kind, ks[c])] = lg_t[rows_t == j]
                    del lg_t

        # (3) student forward: pitch items + replay audio items, then text-only replay items; chunked by tokens
        units = [("p", i) for i in range(len(pitch_idx))] + [("r", k) for k in r_audio] + [("t", k) for k in r_text]
        u_seq, u_lab = [], []
        for src, i in units:
            it = (pbatch if src == "p" else rbatch)["items"][i]
            pr, an = (pb.prompt(it), pb.answer(it)) if src == "p" else (rp.prompt(it), rp.answer(it))
            u_seq.append(pr + an)
            u_lab.append([-100] * len(pr) + an)
        n_p = len(pitch_idx)
        ce_u: Dict[int, float] = {}
        audio_units = [u for u, (src, _) in enumerate(units) if src != "t"]
        text_units = [u for u, (src, _) in enumerate(units) if src == "t"]
        for group in (audio_units, text_units):
            if not group:
                continue
            for ch in chunk_by_tokens([len(u_seq[u]) for u in group], chunk_tokens):
                us = [group[c] for c in ch]
                seqs, labs = [u_seq[u] for u in us], [u_lab[u] for u in us]
                reg = None
                if units[us[0]][0] == "t":
                    ids, am, emb, lab = assemble_text(model, pb, seqs, device, labs)
                    fam = None
                else:
                    keys = P.Split.KEYS
                    fb = {"items": [], **{key: [] for key in keys}}
                    for u in us:
                        src, i = units[u]
                        b = pbatch if src == "p" else rbatch
                        fb["items"].append(b["items"][i])
                        for key in keys:
                            fb[key].append(b[key][i])
                    ov = {}
                    if donors:  # counterfactual absolute channel on the relational items
                        for q, u in enumerate(us):
                            src, i = units[u]
                            task = pbatch["items"][i]["task"] if src == "p" else None
                            if task in donors and rng_cf.random() < cf_p:
                                j = int(rng_cf.choice(donors[task]))
                                if task in P.REL_TASKS:  # melodies: this clip's notes re-pitched onto the donor's
                                    tf, tv = mono_track(fb["sal"][q], fb["voiced_p"][q])
                                    notes = [int(e[2]) for e in train.items[j]["events"]]
                                    ov[q] = cf_repitch(tf, tv, fb["sal"][q], notes)
                                else:  # chords, note counts: the donor's whole channel (its own structure)
                                    db = train.batch([j])
                                    tf, tv = mono_track(db["sal"][0], db["voiced_p"][0])
                                    ov[q] = cf_donor(len(fb["sal"][q]), tf, tv, db["sal"][0])
                    audio = fusion(fb, device, abs_override=ov) if ov else fusion(fb, device)
                    if fused and l1_scale > 0:  # sparsity: a gate that no loss needs open drifts shut
                        reg = l1_scale * (l1_rel * fusion.last_pen[:, 0].sum() + l1_abs * fusion.last_pen[:, 1].sum()) / n_all
                    st = {k: v.detach() for k, v in getattr(fusion, "last_stats", {}).items()}
                    for j, u in enumerate(us):
                        side = "pitch" if units[u][0] == "p" else "replay_audio"
                        if "ratio" in st:
                            acc[f"ratio_{side}"].append(float(st["ratio"][j]))
                        if "gate" in st:
                            acc[f"gate_{side}"].append(float(st["gate"][j]))
                        if "gate_abs" in st:
                            acc[f"gabs_{side}"].append(float(st["gate_abs"][j]))
                    ids, am, emb, fam, lab = P.assemble(model, pb, seqs, audio, fb["mel_len"], device, labs)
                    del audio
                lg, rows, tgt = answer_logits(model, ids, am, emb, fam, lab)
                ce = per_sample_mean(F.cross_entropy(lg.float(), tgt, reduction="none"), rows, len(us))
                loss = ce.sum() / n_all
                if reg is not None:
                    loss = loss + reg
                for j, u in enumerate(us):
                    src, i = units[u]
                    ce_u[u] = float(ce[j])
                    if src == "p" and i in target_s:  # KL(scrubbed || intact) on the relational items' answer tokens
                        t = target_s[i]
                        logp = F.log_softmax(lg[rows == j].float(), -1)
                        assert logp.shape == t.shape, (logp.shape, t.shape)
                        kl_j = (t.exp() * (t - logp)).sum(-1).mean()
                        loss = loss + float(cfg["loss"]["kl_scrub_weight"]) * kl_j / n_all
                        acc["kl_scrub"].append(float(kl_j))
                    key = ("a", i) if src == "r" else ("t", i)
                    if src != "p" and key in t_logits:  # KL(p_base || p_theta) on replay answers
                        s_lg = lg[rows == j]
                        assert s_lg.shape == t_logits[key].shape, (s_lg.shape, t_logits[key].shape)
                        kl_j = kl_tokens(s_lg, t_logits[key], tau).mean()
                        loss = loss + lam * tau * tau * kl_j / n_all
                        acc["kl_replay"].append(float(kl_j))
                loss.backward()
                loss_total += loss.item()
                del lg
        acc["ce_pitch"].append(float(np.mean([ce_u[u] for u in range(n_p)])))
        if len(units) > n_p:
            acc["ce_replay"].append(float(np.mean([ce_u[u] for u in range(n_p, len(units))])))
        del t_logits, target_s

        gn = float(torch.nn.utils.clip_grad_norm_([q for g in groups for q in g["params"]], 1.0))
        if math.isfinite(gn) and math.isfinite(loss_total):
            opt.step()
            acc["loss"].append(loss_total)
        else:
            nan_skips += 1
            emit({"event": "nonfinite_step", "step": step, "loss": loss_total, "grad_norm": gn,
                  "pitch_tasks": [it["task"] for it in pbatch["items"]],
                  "replay": [(it["cat"], it["id"]) for it in rbatch["items"]] if rbatch else []})
        opt.zero_grad(set_to_none=True)
        acc["gn"].append(gn)
        if fused:
            fusion.q_sample = False
        step += 1
        if step % log_every == 0:
            rec = {"event": "train", "step": step, "nonfinite_skips": nan_skips, "lr_scale": round(lr_scale, 4),
                   "gates": fusion.gates(), "sec_per_step": round((time.time() - t0) / max(1, step), 3),
                   "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            rec.update({k: round(float(np.mean(v)), 4) for k, v in acc.items() if v})
            emit(rec)
            acc = {k: [] for k in acc}
            if fused and step % (2 * log_every) == 0:
                emit({"event": "switch_gates", "step": step, "sparsity_scale": round(l1_scale, 3),
                      **gate_readout(fusion, readout_groups(by_cat, rtrain.items if rtrain else None), device)})
        if step % int(cfg["eval_every"]) == 0 or step == total:
            torch.cuda.empty_cache()
            r = P.evaluate(model, fusion, pb, splits["val"], device, bs=eval_bs)
            emit({"event": "val", "step": step, **r["metrics"]})
            if "val" in extra_eval:
                r = P.evaluate(model, fusion, pb, extra_eval["val"], device, bs=eval_bs)
                emit({"event": "val_extra", "step": step, **{k: v for k, v in r["metrics"].items() if k != "by_timbre"}})
            r = P.evaluate(model, fusion, pb, dev_dyads, device, bs=eval_bs)
            emit({"event": "dev_dyads", "step": step, **{k: v for k, v in r["metrics"].items() if k != "by_timbre"},
                  "by_timbre": r["metrics"].get("by_timbre")})
            emit({"event": "monitor", "step": step, **monitor(model, fusion, pb, rp, rdev, device, tau, int(cfg["monitor_n"]))})
            save("_last")
    save("")
    emit({"event": "saved_final", "step": step})

    if not cfg.get("final_eval", True):
        emit({"event": "done", "out": out_dir})
        return
    # ---- final evaluation on every in-house split, with the last weights
    torch.cuda.empty_cache()
    results = {"method": cfg["method"], "run": cfg["run_name"], "config": fcfg_json, "gates": fusion.gates(), "splits": {}}
    for s in eval_splits:
        r = P.evaluate(model, fusion, pb, splits[s], device, bs=eval_bs)
        results["splits"][s] = r["metrics"]
        emit({"event": "eval", "split": s, **r["metrics"]})
        with open(os.path.join(out_dir, f"predictions_{s}.jsonl"), "w", encoding="utf-8") as f:
            for rec in r["records"]:
                f.write(json.dumps(rec) + "\n")
    for s in ("eval_iid", "eval_octave", "eval_timbre"):  # counting / note-naming tasks
        if s not in extra_eval:
            continue
        r = P.evaluate(model, fusion, pb, extra_eval[s], device, bs=eval_bs)
        results.setdefault("extra_splits", {})[s] = r["metrics"]
        emit({"event": "eval_extra", "split": s, **r["metrics"]})
        with open(os.path.join(out_dir, f"predictions_extra_{s}.jsonl"), "w", encoding="utf-8") as f:
            for rec in r["records"]:
                f.write(json.dumps(rec) + "\n")
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    emit({"event": "done", "out": out_dir})


if __name__ == "__main__":
    main()
