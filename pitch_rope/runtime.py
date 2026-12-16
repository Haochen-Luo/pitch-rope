"""Load a trained run (or the base model) for inference: language model + LoRA, fusion module, frozen audio tower,
salience head, prompt layout. Shared by every evaluation script, so all of them feed audio through exactly the
training feature path.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from .backbone import featurize, load_audio_tower, load_feature_extractor, load_lm
from .frontend import PolyTracker
from .fusion import DualFusion, Passthrough, build_fusion
from .paths import BASE_MODEL, Paths
from .prompts import PromptBuilder, assemble
from .question_switch import make_q_encoder


@dataclass
class Runtime:
    model: object
    tok: object
    fusion: torch.nn.Module
    pb: PromptBuilder
    fe: object
    tower: object
    poly: Optional[PolyTracker]
    cfg: Optional[Dict]
    device: str
    name: str

    @torch.no_grad()
    def audio_tokens(self, waves: List[np.ndarray], questions: List[str]):
        """(fused audio embeddings, features) for a batch of clips; ``questions`` feed the question switch."""
        f = featurize(waves, self.fe, self.tower, self.device, poly=self.poly)
        f["q_texts"] = list(questions)  # the question switch reads the question text; the SFT baseline ignores it
        return [x.to(torch.bfloat16) for x in self.fusion(f, self.device)], f

    def prompt_ids(self, question: str, n_audio_tokens: int) -> List[int]:
        pb = self.pb
        return pb.pre + [pb.audio_id] * n_audio_tokens + pb.ids(pb.post + question + pb.tail)

    @torch.no_grad()
    def answer(self, wave: np.ndarray, question: str, max_new: int) -> str:
        """Greedy answer to one clip, KV cache (batch size 1, no padding)."""
        audio, f = self.audio_tokens([wave], [question])
        pb, model, dev = self.pb, self.model, self.device
        ids, am, emb, fam, _ = assemble(model, pb, [self.prompt_ids(question, f["n_audio_tokens"][0])], audio, f["mel_len"], dev)
        out = model(input_ids=ids, inputs_embeds=emb, attention_mask=am, feature_attention_mask=fam, use_cache=True)
        gen = []
        for _ in range(max_new):
            t = int(out.logits[0, -1].float().argmax())
            if t == pb.im_end:
                break
            gen.append(t)
            nid = torch.tensor([[t]], device=dev)
            out = model(input_ids=nid, inputs_embeds=model.get_input_embeddings()(nid), cache=out.cache, use_cache=True)
        return pb.tok.decode(gen)

    @torch.no_grad()
    def choose_ab(self, waves: List[np.ndarray], questions: List[str]) -> tuple:
        """('A' or 'B' per clip, margins logit(A) - logit(B)): whichever token has the larger logit at the first answer position."""
        audio, f = self.audio_tokens(waves, questions)
        pb = self.pb
        a_id, b_id = pb.ids("A")[0], pb.ids("B")[0]
        seqs = [self.prompt_ids(q, n) for q, n in zip(questions, f["n_audio_tokens"])]
        ids, am, emb, fam, _ = assemble(self.model, pb, seqs, audio, f["mel_len"], self.device)
        logits = self.model(input_ids=ids, inputs_embeds=emb, attention_mask=am, feature_attention_mask=fam).logits
        last = am.sum(1) - 1
        lg = logits[torch.arange(len(waves), device=self.device), last].float()
        return ["A" if lg[j, a_id] >= lg[j, b_id] else "B" for j in range(len(waves))], (lg[:, a_id] - lg[:, b_id]).tolist()


def load_run(paths: Paths, run: Optional[str], device: str = "cuda", with_lm: bool = True) -> Runtime:
    """``run``: a directory name below ``<root>/runs`` (Pitch-RoPE, consolidated or not, or the SFT baseline), or None
    for the untouched base model."""
    from peft import PeftModel
    from transformers import AutoTokenizer

    torch.backends.cuda.enable_cudnn_sdp(False)  # as in training
    run_dir = paths.run(run) if run else None
    cfg = json.load(open(os.path.join(run_dir, "fusion_config.json"), encoding="utf-8")) if run else None
    model_dir = paths.model(cfg["host_model"] if cfg else BASE_MODEL)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = load_lm(model_dir, device) if with_lm else None
    fusion: torch.nn.Module = build_fusion(cfg).to(device) if cfg else Passthrough()
    if run:
        if model is not None:
            model = PeftModel.from_pretrained(model, os.path.join(run_dir, "lora")).to(device)
        sd = torch.load(os.path.join(run_dir, "fusion.pt"), map_location=device)
        fusion.load_state_dict(sd)
    if model is not None:
        model.eval()
    fusion.eval()
    poly = None
    if isinstance(fusion, DualFusion):
        if model is not None:
            fusion.q_encoder = make_q_encoder(model, tok, meta=bool(cfg["question_switch"].get("q_meta")))
        poly = PolyTracker(paths.salience_head, device)
    return Runtime(model=model, tok=tok, fusion=fusion, pb=PromptBuilder(tok), fe=load_feature_extractor(model_dir),
                   tower=load_audio_tower(model_dir, device), poly=poly, cfg=cfg, device=device, name=run or "base")
