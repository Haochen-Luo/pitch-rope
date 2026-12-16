#!/usr/bin/env python3
"""Replay targets: the base model's own greedy answers on public inputs (self-distillation), with the training system
prompt and prompt layout.

    python data/replay/make_targets.py                                           # asr_en, asr_zh, sound, text, asr_devclean
    python data/replay/make_targets.py --cats spoken_qa_en,spoken_qa_zh          # the spoken questions
    CUDA_VISIBLE_DEVICES=<g> python data/replay/make_targets.py --shard <k>/<n>  # one process per GPU

Inputs: the manifests written by prepare_manifests.py and the synthesised spoken questions (synthesize_questions.py).
Per item: category, split (train / dev), text prompt drawn from a per-category pool (seeded), audio path or text-only
input. Generation: base Qwen2.5-Omni-7B thinker, no LoRA, no fusion; batched model.generate on the raw audio features
(left padding, audio placeholders expanded by the audio-encoder length rule), greedy, stop at <|im_end|>, at most
--max-new tokens; answers that hit the cap are marked drop (cut answers would teach cut answers), except ASR answers.
ASR rule: normalised WER (en) / CER (zh) of the base transcript against the gold text <= 10% -> target = base output,
KL on; otherwise target = the gold text in the base model's casing / spacing, KL off.
Writes <root>/data/replay/targets/<cat>.<shard>.jsonl (resumable). Audio paths in the records are relative to the raw
replay directory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from pitch_rope.backbone import load_feature_extractor, load_lm  # noqa: E402
from pitch_rope.paths import from_args  # noqa: E402
from pitch_rope.prompts import PromptBuilder  # noqa: E402

PROMPTS = {
    # ASR prompts the base model follows without a chatty tail under the voice-assistant system prompt
    "asr_en": ["Transcribe the English audio into text without any punctuation marks.", "Convert the speech in this clip to text.",
               "Transcribe the audio. Output only the transcript, nothing else."],
    "asr_zh": ["请将这段中文语音转换为纯文本，去掉标点符号。", "请逐字转写这段语音，只输出转写内容，不要添加任何其他文字。"],
    "sound": ["Describe the sound in this audio.", "What can you hear in this recording?",
              "Write a one-sentence caption for this audio clip.", "What is happening in this audio?",
              "Describe the acoustic scene in detail.", "List the main sound sources you hear."],
    "silence": ["What can you hear in this recording?", "Describe the sound in this audio.", "Is anyone speaking in this recording?",
                "Is there any music in this audio?", "What is happening in this audio?"],
    "spoken_qa_en": ["Please answer the question in the audio.", "Respond to the speaker.", "Listen and reply."],
    "spoken_qa_zh": ["请回答录音中的问题。", "请回应说话人。", "请听录音并回答。"],
}
EMPTY_PROMPT_P = 0.7  # spoken questions: share with no text prompt (the voice-assistant setting)
N_TRAIN = {"asr_en": 8000, "asr_zh": 5000, "sound": 5000, "silence": 1000, "noise": 300}
N_DEV = {"asr_en": 32, "asr_zh": 32, "sound": 32, "silence": 16, "text": 32}


def jl(path: str) -> list:
    return [json.loads(x) for x in open(path, encoding="utf-8")] if os.path.exists(path) else []


def build_items(cats: list, seed: int, paths) -> list:
    raw, M = paths.replay_raw, paths.replay_manifests
    rng = np.random.default_rng(seed)
    items = []

    def take(rows, cat, n_train, n_dev, prompt_pool, kind="audio", lang="en", ref_key=None, src=""):
        idx = rng.permutation(len(rows))
        for j, i in enumerate(idx[: n_train + n_dev]):
            r = rows[int(i)]
            split = "dev" if j < n_dev else "train"
            it = {"id": f"{cat}:{src + ':' if src else ''}{r['id']}", "cat": cat, "split": split, "kind": kind, "lang": r.get("lang", lang),
                  "prompt": str(rng.choice(prompt_pool)) if prompt_pool else "", "audio": r.get("path")}
            if ref_key:
                it["ref"] = r[ref_key]
            items.append(it)

    if "asr_en" in cats:
        take(jl(os.path.join(M, "librispeech_train.jsonl")), "asr_en", N_TRAIN["asr_en"], N_DEV["asr_en"], PROMPTS["asr_en"], ref_key="text")
    if "asr_zh" in cats:
        take(jl(os.path.join(M, "aishell_train.jsonl")), "asr_zh", N_TRAIN["asr_zh"], N_DEV["asr_zh"], PROMPTS["asr_zh"], lang="zh", ref_key="text")
    if "sound" in cats:  # the 'sound' replay category = Clotho + silence + weak noise
        # Clotho's evaluation split is that benchmark's test split: never used
        clotho = [r for r in jl(os.path.join(M, "clotho.jsonl")) if r.get("split") != "evaluation"]
        take(clotho, "sound", N_TRAIN["sound"], N_DEV["sound"], PROMPTS["sound"], src="clotho")
        take(jl(os.path.join(M, "silence.jsonl")), "sound", N_TRAIN["silence"], N_DEV["silence"], PROMPTS["silence"], src="silence")
        take(jl(os.path.join(M, "noise.jsonl")), "sound", N_TRAIN["noise"], 0, PROMPTS["silence"], src="noise")
    if "text" in cats:
        rows = jl(os.path.join(M, "text_only.jsonl"))
        nd = N_DEV["text"]
        for j, r in enumerate(rows):
            items.append({"id": f"text:{r['id']}", "cat": "text", "split": "dev" if j < nd else "train",
                          "kind": "text", "lang": r.get("lang", "en"), "prompt": r["text"], "audio": None})
    for lang in ("en", "zh"):
        cat = f"spoken_qa_{lang}"
        if cat not in cats:
            continue
        tts = {r["id"]: r for r in jl(os.path.join(paths.replay_tts, "manifest.jsonl")) if r.get("keep")}
        for split, src in (("train", os.path.join(M, f"spoken_qa_{lang}.jsonl")), ("dev", os.path.join(M, f"dev_spoken_{lang}.jsonl"))):
            for r in jl(src):
                t = tts.get(r["id"])
                if t is None:
                    continue
                pr = "" if rng.random() < EMPTY_PROMPT_P else str(rng.choice(PROMPTS[cat]))
                items.append({"id": f"{cat}:{r['id']}", "cat": cat, "split": split, "kind": "audio", "lang": lang,
                              "prompt": pr, "audio": os.path.relpath(os.path.join(paths.replay_tts, f"{r['id']}.wav"), raw),
                              "question": r["text"]})
    if "asr_devclean" in cats:  # monitor only (LibriSpeech dev-clean, never a test split)
        root = os.path.join(raw, "librispeech", "extracted", "LibriSpeech", "dev-clean")
        rows = []
        for dp, _, fs in sorted(os.walk(root)):
            for f in sorted(fs):
                if f.endswith(".trans.txt"):
                    for line in open(os.path.join(dp, f), encoding="utf-8"):
                        uid, text = line.strip().split(" ", 1)
                        rows.append({"id": uid, "path": os.path.relpath(os.path.join(dp, uid + ".flac"), raw), "text": text})
        take(rows, "asr_devclean", 0, 64, [PROMPTS["asr_en"][0]], ref_key="text")
    return items


def norm_en(t: str) -> list:
    return re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()


def norm_zh(t: str) -> list:
    return list(re.sub(r"[^一-鿿0-9a-zA-Z]", "", t))


def edit(a: list, b: list) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)]


def gold_in_base_style(ref: str, lang: str, prompt: str = "") -> str:
    """Gold transcript in the base model's casing and spacing (no punctuation is added)."""
    if lang == "zh":
        return re.sub(r"\s+", "", ref)
    s = ref.lower()
    if "without any punctuation" in prompt:  # the base model answers this prompt in lower case
        return s
    s = re.sub(r"\bi\b", "I", s)
    return s[:1].upper() + s[1:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--cats", default="asr_en,asr_zh,sound,text,asr_devclean")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--asr-max-err", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--model", default="Qwen2.5-Omni-7B")
    args = ap.parse_args()
    import librosa
    from transformers import AutoTokenizer

    paths = from_args(args)
    raw = paths.replay_raw
    model_dir = paths.model(args.model)
    out_dir = paths.ensure(paths.replay_targets)
    si, sn = map(int, args.shard.split("/"))
    cats = args.cats.split(",")
    items = [it for k, it in enumerate(build_items(cats, args.seed, paths)) if k % sn == si]
    outs, done = {}, set()
    for c in cats:
        p = os.path.join(out_dir, f"{c}.{si}.jsonl")
        done |= {r["id"] for r in jl(p)}
        outs[c] = open(p, "a", encoding="utf-8")
    items = [it for it in items if it["id"] not in done]
    print(f"[targets] shard {args.shard}: {len(items)} items to do ({len(done)} done)", flush=True)

    tok = AutoTokenizer.from_pretrained(model_dir)
    pb = PromptBuilder(tok)
    fe = load_feature_extractor(model_dir)
    model = load_lm(model_dir, "cuda").eval()
    im_end = pb.im_end
    eos = [im_end] + [t for t in (tok.convert_tokens_to_ids("<|endoftext|>"),) if t is not None]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[-1]
    audio_id = pb.audio_id
    pre_a = pb.pre  # same layout as training
    pre_t = tok(pb.user_open, add_special_tokens=False).input_ids
    tail = pb.tail
    waves = {}
    for it in items:
        if it["kind"] == "audio":
            waves[it["id"]] = librosa.load(os.path.join(raw, it["audio"]), sr=16000, mono=True)[0].astype(np.float32)
    # never mix audio and text in one generate call; bucket by length so padding stays small
    batches = []
    for kind in ("audio", "text"):
        sub = sorted([it for it in items if it["kind"] == kind], key=lambda it: len(waves.get(it["id"], ())) or len(it["prompt"]))
        batches += [sub[b0:b0 + args.bs] for b0 in range(0, len(sub), args.bs)]
    t0, n_done = time.time(), 0
    for bi, batch in enumerate(batches):
        seqs, kw = [], {}
        if batch[0]["kind"] == "audio":
            ws = [waves[it["id"]] for it in batch]
            feats = fe(ws, sampling_rate=16000, return_attention_mask=True, padding="longest", truncation=False, return_tensors="pt")
            mel = feats["attention_mask"].sum(-1)
            ntok = ((((mel - 1) // 2 + 1) - 2) // 2 + 1).tolist()
            for it, n in zip(batch, ntok):
                seqs.append(pre_a + [audio_id] * n + tok("<|audio_eos|>" + it["prompt"] + tail, add_special_tokens=False).input_ids)
            kw = {"input_features": feats["input_features"].to("cuda", torch.bfloat16), "feature_attention_mask": feats["attention_mask"].cuda()}
        else:
            for it in batch:
                seqs.append(pre_t + tok(it["prompt"] + tail, add_special_tokens=False).input_ids)
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), pad)
        am = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s)
            am[i, L - len(s):] = 1
        with torch.no_grad():
            out = model.generate(input_ids=ids.cuda(), attention_mask=am.cuda(), max_new_tokens=args.max_new, do_sample=False,
                                 eos_token_id=eos, pad_token_id=pad, **kw)
        new = out[:, L:].tolist()
        for it, o in zip(batch, new):
            gen = []
            for t in o:
                if t in eos:
                    break
                gen.append(t)
            rec = dict(it, target_ids=gen, target_text=tok.decode(gen), n_new=len(gen), hit_cap=len(gen) >= args.max_new, kl=True)
            rec["base_text"] = rec["target_text"]
            if "ref" in it and it["cat"] in ("asr_en", "asr_zh", "asr_devclean"):
                zh = it["lang"] == "zh"
                r, h = (norm_zh if zh else norm_en)(it["ref"]), (norm_zh if zh else norm_en)(rec["target_text"])
                rec["err"] = round(edit(r, h) / max(1, len(r)), 4)
                if rec["err"] > args.asr_max_err and it["cat"] != "asr_devclean":
                    g = gold_in_base_style(it["ref"], it["lang"], it["prompt"])
                    rec.update(target_text=g, target_ids=tok(g, add_special_tokens=False).input_ids, kl=False, target_from="gold")
            rec["drop"] = bool(rec["hit_cap"] and it["cat"] not in ("asr_en", "asr_zh"))
            outs[it["cat"]].write(json.dumps(rec, ensure_ascii=False) + "\n")
            outs[it["cat"]].flush()
        n_done += len(batch)
        if bi % 10 == 0:
            print(f"[targets] {n_done}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
