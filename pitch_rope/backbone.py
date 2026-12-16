"""The frozen Qwen2.5-Omni-7B pieces: language model (thinker), audio tower, feature extractor, and the per-clip
featurisation that every data and evaluation script shares.

The audio tower is loaded alone from the checkpoint shards (keys ``thinker.audio_tower.*``), so the language model is
only loaded where it is needed.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .synth import SR, level_features


def load_lm(model_dir: str, device: str = "cuda", **extra):
    """Qwen2.5-Omni thinker in bf16."""
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration

    return Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, **extra).to(device)


def llm_width(model_dir: str) -> int:
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    return int((c.get("thinker_config") or c)["text_config"]["hidden_size"])


def load_feature_extractor(model_dir: Optional[str]):
    from transformers import WhisperFeatureExtractor

    if model_dir and os.path.exists(os.path.join(model_dir, "preprocessor_config.json")):
        return WhisperFeatureExtractor.from_pretrained(model_dir)
    return WhisperFeatureExtractor(feature_size=128, chunk_length=300)


def load_audio_tower(model_dir: str, device: str) -> nn.Module:
    from safetensors import safe_open
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniAudioEncoderConfig
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder

    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        audio_cfg = json.load(f)["thinker_config"]["audio_config"]
    tower = Qwen2_5OmniAudioEncoder(Qwen2_5OmniAudioEncoderConfig.from_dict(audio_cfg))
    with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    prefix = "thinker.audio_tower."
    by_shard: Dict[str, List[str]] = {}
    for key, shard in weight_map.items():
        if key.startswith(prefix):
            by_shard.setdefault(shard, []).append(key)
    state = {}
    for shard, keys in by_shard.items():
        with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as f:
            for key in keys:
                state[key[len(prefix):]] = f.get_tensor(key)
    missing, unexpected = tower.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"audio tower weights do not match: missing={missing[:5]} unexpected={unexpected[:5]}")
    return tower.float().eval().to(device)


@torch.no_grad()
def encode_batch(waves: Sequence[np.ndarray], fe, tower, device: str):
    """(list of [T_i, D] tower outputs at 25 Hz, mel lengths [B], tower output lengths [B])."""
    feats = fe(list(waves), sampling_rate=SR, return_attention_mask=True, padding="longest", truncation=False,
               return_tensors="pt")
    mel = feats["input_features"]
    mel_lens = feats["attention_mask"].sum(-1).long()
    aft_lens, out_lens = tower._get_feat_extract_output_lengths(mel_lens)
    # the tower takes all clips concatenated along time without padding: [n_mels, sum(mel_lens)]
    mel_flat = torch.cat([mel[b, :, : int(mel_lens[b])] for b in range(mel.shape[0])], dim=1)
    out = tower(mel_flat.to(device), feature_lens=mel_lens.to(device), aftercnn_lens=aft_lens.to(device)).last_hidden_state
    if int(out_lens.sum()) != out.shape[0]:
        raise RuntimeError(f"encoder output length {out.shape[0]} != expected {int(out_lens.sum())}")
    return list(torch.split(out.float().cpu(), out_lens.tolist())), mel_lens, out_lens


@torch.no_grad()
def featurize(waves: List[np.ndarray], fe, tower, device: str, poly=None) -> Dict:
    """The stored features of a clip batch, exactly the training feature path.

    enc_final   [T, 3584] bf16, the audio tower output (what the language model normally receives)
    level       [T, 2] float32, clip-normalised level and its change (key-invariant frame scalars)
    mel_len     number of mel frames (needed for the 3D rotary positions)
    n_audio_tokens T
    sal / voiced_p  25 Hz salience field [T, 192] fp16 and 'any note' voicing [T] (if ``poly`` is given)"""
    frames, mel_lens, out_lens = encode_batch(waves, fe, tower, device)
    out = {k: [] for k in ("enc_final", "level", "mel_len", "n_audio_tokens")}
    for j, w in enumerate(waves):
        T = int(out_lens[j])
        out["enc_final"].append(frames[j].to(torch.bfloat16))
        out["level"].append(torch.from_numpy(level_features(w, T)))
        out["mel_len"].append(int(mel_lens[j]))
        out["n_audio_tokens"].append(T)
    if poly is not None:
        from .frontend import salience_features

        out.update(salience_features(poly, waves, out["n_audio_tokens"]))
    return out
