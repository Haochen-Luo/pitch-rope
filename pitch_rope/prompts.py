"""Prompt layout, batch assembly and in-house scoring of the pitch tasks.

``PromptBuilder`` builds the Qwen2.5-Omni chat layout (system turn, audio placeholders, question, assistant turn);
``assemble`` scatters the (fused) audio embeddings into the token embeddings; ``evaluate`` decodes greedily (A/B tasks:
the larger of the 'A' and 'B' logits) and scores each task exactly.
"""

from __future__ import annotations

import re
from typing import Dict, List

import numpy as np
import torch

from .questions import QUESTIONS

SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory "
          "and visual inputs, as well as generating text and speech.")
LORA_PATTERN = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
EVAL_SPLITS = ["iid", "register_high", "register_low", "timbre_heldout", "detuned"]
MAX_NEW = {"interval": 5, "transpose": 5, "contour": 36, "timbre_id": 4, "register_band": 4, "same_diff_register": 5,
           "chord_quality": 6, "dyad_simul": 4, "chord_count": 3,
           "seq_count": 3, "note_pitch": 6, "seq_pitches": 24, "chord_pitches": 20}
SYM_TASKS = ("note_pitch", "seq_pitches", "chord_pitches")
SOLFEGE = ["do", "do#", "re", "re#", "mi", "fa", "fa#", "sol", "sol#", "la", "la#", "si"]
_NAMES = ["c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b"]
LETTER_TASKS = ("same_diff", "timbre_same", "rhythm_faster", "prog_same")  # answered by comparing the 'A' / 'B' logits
REL_TASKS = ("contour", "interval", "same_diff", "transpose")  # melodic relational tasks (monophonic stream)
CHORD_REL_TASKS = ("chord_quality", "dyad_simul", "chord_count", "prog_same")  # chord relational tasks


def _sym_tokens(text: str) -> List[str]:
    return [t.strip(".") for t in re.split(r"[\s,;]+", text.lower().replace("♯", "#")) if t.strip(".")]


def _pitch_class(tok: str):
    """Pitch class of an SPN name (c#4), a MIDI number (61) or a fixed-do syllable (do#); None if unparsable."""
    m = re.fullmatch(r"([a-g])([#b]*)(-?\d+)", tok)
    if m:
        return (_NAMES.index(m.group(1)) + m.group(2).count("#") - m.group(2).count("b")) % 12
    if re.fullmatch(r"\d+", tok):
        return int(tok) % 12
    return SOLFEGE.index(tok) if tok in SOLFEGE else None


class Split:
    """One ``<split>.pt`` file of the pitch-task data (memory-mapped)."""

    KEYS = ("enc_final", "level", "mel_len", "sal", "voiced_p")

    def __init__(self, path: str):
        d = torch.load(path, weights_only=False, mmap=True)
        self.items = d["items"]
        self.d = d

    def __len__(self):
        return len(self.items)

    def batch(self, idx) -> Dict:
        return {"items": [self.items[i] for i in idx], **{k: [self.d[k][i] for i in idx] for k in self.KEYS}}


class PromptBuilder:
    def __init__(self, tok):
        self.tok = tok
        self.system = SYSTEM
        self.audio_id = tok.convert_tokens_to_ids("<|AUDIO|>")
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.post = "<|audio_eos|>"  # text right after the audio placeholders
        self.user_open = f"<|im_start|>system\n{self.system}<|im_end|>\n<|im_start|>user\n"
        self.tail = "<|im_end|>\n<|im_start|>assistant\n"
        self.pre = tok(self.user_open + "<|audio_bos|>", add_special_tokens=False).input_ids
        self.cache: Dict[str, List[int]] = {}

    def ids(self, text: str) -> List[int]:
        if text not in self.cache:
            self.cache[text] = self.tok(text, add_special_tokens=False).input_ids
        return self.cache[text]

    def prompt(self, it: Dict) -> List[int]:
        q = it.get("q_text") or QUESTIONS[it["task"]][it["q"]]  # q_text: the wording drawn for this step
        return self.pre + [self.audio_id] * it["n_audio_tokens"] + self.ids(self.post + q + self.tail)

    def answer(self, it: Dict) -> List[int]:
        return self.ids(it["answer"]) + [self.im_end]


def assemble(model, pb: PromptBuilder, seqs: List[List[int]], audio: List[torch.Tensor], mel_lens: List[int],
             device: str, labels: List[List[int]] = None):
    B = len(seqs)
    L = max(len(s) for s in seqs)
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
    emb = model.get_input_embeddings()(ids)
    mask = (ids == pb.audio_id).unsqueeze(-1)
    emb = emb.masked_scatter(mask, torch.cat(audio).to(emb.dtype))
    fam = torch.zeros(B, max(mel_lens), dtype=torch.long, device=device)
    for i, m in enumerate(mel_lens):
        fam[i, :m] = 1
    return ids, am, emb, fam, lab


INT_RE = re.compile(r"[+-]?\d+")


def score(it: Dict, text: str) -> Dict:
    if it["task"] in SYM_TASKS:  # exact token sequence; note_acc = positional share, pc_acc = pitch classes only
        pred, tgt = _sym_tokens(text), _sym_tokens(it["answer"])
        note = float(np.mean([i < len(pred) and pred[i] == t for i, t in enumerate(tgt)]))
        pc = float(np.mean([i < len(pred) and _pitch_class(pred[i]) is not None and _pitch_class(pred[i]) == _pitch_class(t)
                            for i, t in enumerate(tgt)]))
        return {"correct": pred == tgt, "note_acc": note, "pc_acc": pc}
    if it["task"] in ("interval", "transpose", "dyad_simul", "chord_count", "seq_count"):
        m = INT_RE.search(text)
        pred = int(m.group()) if m else None
        tgt = int(it["answer"])
        return {"correct": pred == tgt, "abs_err": abs(pred - tgt) if pred is not None else None}
    if it["task"] == "contour":
        pred = [int(x) for x in INT_RE.findall(text)]
        tgt = [int(x) for x in INT_RE.findall(it["answer"])]
        step = np.mean([i < len(pred) and pred[i] == t for i, t in enumerate(tgt)])
        return {"correct": pred == tgt, "step_acc": float(step)}
    if it["task"] == "chord_quality":
        norm = lambda x: " ".join(re.sub(r"[^a-z0-9 ]", " ", x.lower()).split())  # noqa: E731
        return {"correct": norm(text) == norm(it["answer"])}
    if it["task"] in ("timbre_id", "register_band"):
        return {"correct": re.sub(r"[^a-z]", "", text.lower()) == it["answer"]}
    if it["task"] == "same_diff_register":
        words = re.findall(r"[A-Za-z]+", text)
        letter = words[0] if words else ""
        direction = next((w.lower() for w in words if w.lower() in ("higher", "lower")), "")
        tl, td = it["answer"].split()
        return {"correct": letter == tl and direction == td, "same_part": letter == tl, "height_part": direction == td}
    return {"correct": text.strip()[:1] == it["answer"]}


@torch.no_grad()
def evaluate(model, fusion, pb, split: Split, device: str, bs: int = 32, limit: int = 0) -> Dict:
    model.eval()
    fusion.eval()
    a_id, b_id = pb.ids("A")[0], pb.ids("B")[0]
    n = len(split) if not limit else min(limit, len(split))
    recs = []
    for start in range(0, n, bs):
        idx = list(range(start, min(n, start + bs)))
        batch = split.batch(idx)
        audio = [a.to(torch.bfloat16) for a in fusion(batch, device)]
        prompts = [pb.prompt(it) for it in batch["items"]]
        gen = [[] for _ in idx]
        done = [False] * len(idx)
        max_new = max(MAX_NEW.get(it["task"], 1) for it in batch["items"])
        for step in range(max_new):
            seqs = [p + g for p, g in zip(prompts, gen)]
            ids, am, emb, fam, _ = assemble(model, pb, seqs, audio, batch["mel_len"], device)
            logits = model(input_ids=ids, inputs_embeds=emb, attention_mask=am, feature_attention_mask=fam).logits
            last = am.sum(1) - 1
            lg = logits[torch.arange(len(idx), device=device), last].float()
            for i, it in enumerate(batch["items"]):
                if done[i]:
                    continue
                if it["task"] in LETTER_TASKS:
                    gen[i] = [a_id if lg[i, a_id] >= lg[i, b_id] else b_id]
                    done[i] = True
                    continue
                t = int(lg[i].argmax())
                if t == pb.im_end or len(gen[i]) >= MAX_NEW[it["task"]]:
                    done[i] = True
                else:
                    gen[i].append(t)
            if all(done):
                break
        for it, g in zip(batch["items"], gen):
            text = pb.tok.decode(g)
            recs.append(dict(task=it["task"], answer=it["answer"], pred=text, timbre=it["timbre"], **score(it, text),
                             **({"fmt": it["info"]["fmt"]} if isinstance(it.get("info"), dict) and "fmt" in it["info"] else {})))
    out: Dict = {}
    for task in sorted({r["task"] for r in recs}):
        rs = [r for r in recs if r["task"] == task]
        cell = {"n": len(rs), "acc": round(float(np.mean([r["correct"] for r in rs])), 4)}
        if task == "contour":
            cell["step_acc"] = round(float(np.mean([r["step_acc"] for r in rs])), 4)
        if task in SYM_TASKS:
            cell["note_acc"] = round(float(np.mean([r["note_acc"] for r in rs])), 4)
            cell["pc_acc"] = round(float(np.mean([r["pc_acc"] for r in rs])), 4)
        if task in ("note_pitch", "seq_pitches", "chord_pitches"):  # per answer format (spn / midi / solfege)
            for fmt in sorted({r.get("fmt") for r in rs if r.get("fmt")}):
                sub = [r for r in rs if r.get("fmt") == fmt]
                cell[f"acc_{fmt}"] = round(float(np.mean([r["correct"] for r in sub])), 4)
        if task in ("interval", "transpose"):
            errs = [r["abs_err"] for r in rs if r["abs_err"] is not None]
            cell["mae"] = round(float(np.mean(errs)), 3) if errs else None
            cell["unparsed"] = sum(r["abs_err"] is None for r in rs)
        if task == "same_diff_register":
            cell["same_part_acc"] = round(float(np.mean([r["same_part"] for r in rs])), 4)
            cell["height_part_acc"] = round(float(np.mean([r["height_part"] for r in rs])), 4)
        if task in LETTER_TASKS:
            for lab in ("A", "B"):
                sub = [r for r in rs if r["answer"] == lab]
                cell[f"acc_{lab}"] = round(float(np.mean([r["correct"] for r in sub])), 4) if sub else None
            have = [cell[k] for k in ("acc_A", "acc_B") if cell[k] is not None]
            cell["balanced_acc"] = round(float(np.mean(have)), 4) if have else None
        out[task] = cell
    out["mean_acc"] = round(float(np.mean([out[t]["acc"] for t in out])), 4)
    pitch = [r for r in recs if r["task"] in ("interval", "contour", "same_diff", "transpose")]
    if pitch and len(pitch) < len(recs):  # the four core relational tasks alone
        out["base_tasks_mean_acc"] = round(float(np.mean([out[t]["acc"] for t in ("interval", "contour", "same_diff", "transpose")
                                                           if t in out])), 4)
    by_t: Dict[str, Dict[str, float]] = {}
    for tim in sorted({r["timbre"] for r in recs}):
        rs_t = [r for r in recs if r["timbre"] == tim]
        by_t[tim] = {t: round(float(np.mean([r["correct"] for r in rs_t if r["task"] == t])), 4)
                     for t in sorted({r["task"] for r in rs_t})}
        by_t[tim]["mean_acc"] = round(float(np.mean(list(by_t[tim].values()))), 4)
    out["by_timbre"] = by_t
    model.train()
    fusion.train()
    return {"metrics": out, "examples": recs[:12], "records": recs}
