"""The question switch.

A small gate head reads one vector per question, taken from the frozen base language model (adapter off, no audio),
and gives two hard-concrete gate values per item: ``gate_rel`` (the whole injection) and ``gate_abs`` (the absolute
height channels). It sees the question text only, never the audio, so it cannot become a switch for "looks like our
synthetic clips".

Training has two stages inside one run (``stage2_at``): stage 1 trains the head without sampling and without sparsity
so the streams and the late A/B comparison tasks are learned first; at ``stage2_at`` the head is re-initialised (bias
``switch_bias``, last layer zero), its optimiser state cleared, and from then on the gates are sampled and a sparsity
term acts on the probability of a non-zero gate. ``consolidate.py`` then replaces the 32-hidden-unit head by a linear
read-out of the same question feature, fitted to reproduce the routing the sparse head discovered.
"""

from __future__ import annotations

import contextlib
from typing import Dict, List

import torch
import torch.nn.functional as F

from . import questions as Q
from .fusion import gate_values

# The base LLM is asked what the question is about and its last-position state is the question feature; a linear
# read-out fitted on the trained wordings carries over to unseen sentence frames.
Q_META = "Question: {q}\nWhat is the listener asked to judge here? In a few words:"


def make_q_encoder(model, tok, meta: bool = True):
    """Question text -> one vector, from the frozen base LLM (adapter off, no gradient). ``meta=True``: the
    last-position state of ``Q_META``; ``meta=False``: the mean over the tokens of "Question: " + text, taken from the
    last hidden layer. Cached per string."""
    cache: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def enc(texts: List[str]) -> torch.Tensor:
        for t in texts:
            if t in cache:
                continue
            dev = model.get_input_embeddings().weight.device
            ids = tok([Q_META.format(q=t) if meta else "Question: " + t], return_tensors="pt", add_special_tokens=False,
                      truncation=True, max_length=384 if meta else 256).input_ids.to(dev)
            off = model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext()
            with off:
                hs = model(input_ids=ids, inputs_embeds=model.get_input_embeddings()(ids), attention_mask=torch.ones_like(ids),
                           output_hidden_states=True).hidden_states[-1]
            cache[t] = (hs[:, -1].float()[0] if meta else hs[:, :].float().mean(1)[0]).cpu()
        return torch.stack([cache[t] for t in texts])

    enc.meta = bool(meta)
    return enc


def gate_readout(fusion, groups: Dict[str, List[str]], device: str) -> Dict:
    """Mean (gate_rel, gate_abs) over each group of question texts (training log and consolidation)."""
    out = {}
    with torch.no_grad():
        for name, texts in groups.items():
            q = fusion.q_encoder(texts).to(device).float()
            g = gate_values(fusion.question_switch(F.layer_norm(q, (q.shape[-1],))), hc_r=fusion.hc_r)[0]
            out[name] = [round(float(x), 3) for x in g.mean(0)]
    return out


def readout_groups(replay_by_cat=None, replay_items=None) -> Dict[str, List[str]]:
    """Wordings never trained on (held), the stored prompts, and replay prompts."""
    groups = {f"held:{t}": qs for t, qs in Q.HELD.items()}
    groups.update({f"own:{t}": Q.QUESTIONS[t] for t in Q.HELD})
    if replay_by_cat is not None:
        for c, idx in replay_by_cat.items():
            prs = sorted({replay_items[i]["prompt"] for i in idx[:400] if replay_items[i]["kind"] != "text"})[:20]
            if prs:
                groups[f"replay:{c}"] = prs
    return groups
