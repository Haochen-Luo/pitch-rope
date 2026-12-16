"""Dual-stream fusion module: what is added to the audio tokens the language model receives.

Two relational streams read the pitch front end and add key-invariant tokens to the frozen audio-tower output:

* the monophonic stream follows the dominant peak of the salience field (one log-frequency per frame);
* the polyphonic stream reads the whole field (characteristic-function rotations, lag autocorrelation, chroma
  bispectrum).

Two absolute-height channels (a Fourier embedding of the monophonic pitch, a small MLP on the field) carry the
covariant pitch for questions that name notes or registers. A soft router weights the two relational streams by the
number of notes in the frame. The question switch (see ``question_switch.py``) gives two gate values per item from the
question text alone: ``gate_rel`` scales the whole injection, ``gate_abs`` scales the absolute channels before the cap.
The injection is then norm-capped relative to the audio token norm and added; with all gates shut the module is the
identity.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import questions as Q
from .encoder import PitchRoPERelationalEncoder

N_BINS = 192  # salience bins: 24 per octave from MIDI 12 (two per semitone)

# --------------------------------------------------------------------------------------------------
# front-end read-outs
# --------------------------------------------------------------------------------------------------
FIELD_PEAK_MIN = 0.5  # a frame of the field readout is voiced if the polyphonic voicing is on and the field exceeds this
FIELD_POOL = 3  # frames over which the field is max-pooled to choose the bin
HARMONIC_BINS = (24, 38, 48, 56, 62)  # 12, 19, 24, 28, 31 semitones at 2 bins per semitone (partials 2, 3, 4, 5, 6)


def field_track(sal: torch.Tensor, vp: torch.Tensor, fmin_midi: float = 12.0, bins_per_semitone: float = 2.0,
                return_peak: bool = False):
    """Monophonic readout of the salience field. sal [..., T, F], vp [..., T].

    Per 25 Hz frame the bin is the strongest one of the field max-pooled over FIELD_POOL frames (at a note's first and
    last frames a vowel's partial can be stronger than its fundamental; the neighbouring frame's fundamental then
    wins), refined by parabolic interpolation on the frame's own field; the frame is voiced if the polyphonic voicing
    is on and the frame's own field exceeds FIELD_PEAK_MIN within one bin of the chosen one.
    Returns (log2(f / 440 Hz), voiced) [..., T], and the field's value at the chosen pitch if ``return_peak``."""
    s = sal.float()
    x = s.transpose(-1, -2)
    sm = F.max_pool1d(x.reshape(-1, x.shape[-2], x.shape[-1]), FIELD_POOL, 1, FIELD_POOL // 2).reshape(x.shape).transpose(-1, -2)
    b = sm.argmax(-1)
    c = s.gather(-1, b[..., None]).squeeze(-1)
    sl = s.gather(-1, (b - 1).clamp(min=0)[..., None]).squeeze(-1)
    sr = s.gather(-1, (b + 1).clamp(max=s.shape[-1] - 1)[..., None]).squeeze(-1)
    den = sl - 2 * c + sr
    delta = torch.where(den.abs() > 1e-6, 0.5 * (sl - sr) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    midi = fmin_midi + (b.float() + delta) / bins_per_semitone
    loc = torch.maximum(c, torch.maximum(sl, sr))
    voiced = ((vp.float() > 0.5) & (loc > FIELD_PEAK_MIN)).float()
    f0 = (midi - 69.0) / 12.0
    return (f0, voiced, loc) if return_peak else (f0, voiced)


def jump_features(f0: torch.Tensor, vo: torch.Tensor, sal: torch.Tensor) -> torch.Tensor:
    """Two frame scalars invariant to a global shift of pitch, appended to the invariant input: the f0 jump in
    semitones between voiced neighbours (clamped at 4) plus an onset pulse at unvoiced->voiced; the half-wave
    rectified flux of the floor-removed salience field / one note's mass (clamped at 4). Padding frames give 0."""
    jump = ((f0[:, 1:] - f0[:, :-1]).abs() * 12.0).clamp(max=4.0) * vo[:, 1:] * vo[:, :-1] + vo[:, 1:] * (1.0 - vo[:, :-1])
    jump = torch.cat([vo[:, :1], jump], 1)
    s = (sal.float() - 0.05).clamp(min=0.0)
    flux = F.relu(s[:, 1:] - s[:, :-1]).sum(-1)
    flux = torch.cat([s[:, :1].sum(-1), flux], 1).clamp(max=4.0 * 1.75) / 1.75
    return torch.stack([jump, flux], -1)


def route_weights(sal: torch.Tensor):
    """Soft separation of the two relational streams by the number of notes in the frame. sal [B, T, F]. Returns
    (w_mono, w_poly) [B, T], each a factor in (0, 1) on that stream's injection:
      w_mono = 1 - sigmoid((n_h - 1.5) * 4), n_h = peaks above 0.5 not counting a peak that sits a harmonic interval
               above another peak (on chords the monophonic readout jumps between the chord tones: it is turned down
               only when the frame holds several notes that are not partials of one another);
      w_poly = sigmoid((n - 1.5) * 4), n = all peaks above 0.5 (turned down only on frames with a single peak)."""
    s = sal.float()
    B, T, Fb = s.shape
    mx = F.max_pool1d(s.reshape(B * T, 1, Fb), 3, 1, 1).reshape(B, T, Fb)
    peak = ((s >= mx - 1e-6) & (s > 0.5)).float()
    near = F.max_pool1d(peak.reshape(B * T, 1, Fb), 3, 1, 1).reshape(B, T, Fb)
    harm = torch.zeros_like(peak)
    for o in HARMONIC_BINS:
        harm[..., o:] = torch.maximum(harm[..., o:], near[..., :-o])
    n_all, n_h = peak.sum(-1), (peak * (1.0 - harm)).sum(-1)
    return 1.0 - torch.sigmoid((n_h - 1.5) * 4.0), torch.sigmoid((n_all - 1.5) * 4.0)


# --------------------------------------------------------------------------------------------------
# counterfactual absolute channel (training only)
# --------------------------------------------------------------------------------------------------
def note_segments(midi: np.ndarray, voiced: np.ndarray) -> List[List[int]]:
    """Voiced runs of a 25 Hz track, split where two consecutive voiced frames differ by more than 0.7 semitone."""
    segs, cur = [], []
    for t in range(len(midi)):
        if voiced[t] > 0.5:
            if cur and abs(midi[t] - midi[cur[-1]]) > 0.7:
                segs.append(cur)
                cur = []
            cur.append(t)
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return segs


def cf_repitch(f0: torch.Tensor, voiced: torch.Tensor, sal: torch.Tensor, donor_midis: List[int]):
    """Counterfactual absolute channel of a monophonic relational item: every tracked note is moved by an integer
    number of semitones onto the notes of an independent item of the same task (by note index, cycled). The track
    keeps its own note boundaries, voicing and frame-level texture; only the pitches are those of the donor.
    Returns (f0_h [T], sal_h [T, F]): the height track and the salience field shifted by the same amount (2 bins per
    semitone, zero fill) for the polyphonic height head. Unvoiced frames take the shift of the nearest note."""
    midi = 69.0 + 12.0 * f0.float().numpy()
    T = len(midi)
    off, has = np.zeros(T), np.zeros(T, dtype=bool)
    for k, seg in enumerate(note_segments(midi, voiced.float().numpy())):
        off[seg] = donor_midis[k % len(donor_midis)] - round(float(np.median(midi[seg])))
        has[seg] = True
    if has.any():
        idx = np.where(has)[0]
        off = off[idx[np.abs(np.arange(T)[:, None] - idx[None, :]).argmin(1)]]
    f0_h = f0.float() + torch.from_numpy(off / 12.0).float()
    Fb = sal.shape[1]
    src = torch.arange(Fb)[None, :] - torch.from_numpy(2 * off).long()[:, None]  # out[t, b] = sal[t, b - shift_t]
    ok = (src >= 0) & (src < Fb)
    sal_h = torch.where(ok, sal.float().gather(1, src.clamp(0, Fb - 1)), torch.zeros(()))
    return f0_h, sal_h


def cf_donor(T: int, d_f0: torch.Tensor, d_voiced: torch.Tensor, d_sal: torch.Tensor):
    """Counterfactual absolute channel of a chord item: the height track and salience field of an independent item
    of the same task, resampled in time to T frames. The donor's unvoiced frames carry its nearest voiced pitch."""
    f = d_f0.float().numpy().copy()
    v = d_voiced.float().numpy() > 0.5
    if v.any():
        vi = np.where(v)[0]
        f = f[vi[np.abs(np.arange(len(f))[:, None] - vi[None, :]).argmin(1)]]
    idx = (torch.arange(T) * len(f) // max(T, 1)).clamp(max=len(f) - 1)
    return torch.from_numpy(f)[idx], d_sal[idx].float()


# --------------------------------------------------------------------------------------------------
# the module
# --------------------------------------------------------------------------------------------------
class PolyHeightHead(nn.Module):
    """Key-covariant height of the polyphonic field. Input per frame: the floor-removed salience [192], its octave-
    folded chroma [12] (pitch-class energy that carries over to unseen octaves) and the polyphonic voicing [1]. The
    chroma pools each semitone's centre bin (even bins: bin 2s = MIDI 12 + s) with half of each neighbouring half-
    semitone bin, so a note leaks equally to both sides."""

    def __init__(self, d_llm: int, n_bins: int = N_BINS):
        super().__init__()
        assert n_bins % 24 == 0
        self.mlp = nn.Sequential(nn.Linear(n_bins + 12 + 1, d_llm // 4), nn.SiLU(), nn.Linear(d_llm // 4, d_llm))

    @staticmethod
    def chroma(s_clean: torch.Tensor) -> torch.Tensor:
        B, T, Fb = s_clean.shape
        pairs = s_clean.view(B, T, Fb // 2, 2)
        centre, upper = pairs[..., 0], pairs[..., 1]
        lower = F.pad(upper[..., :-1], (1, 0))  # the half-semitone bin just below each centre
        semi = centre + 0.5 * (upper + lower)
        return semi.view(B, T, Fb // 24, 12).sum(2)

    def forward(self, sal: torch.Tensor, vp: torch.Tensor) -> torch.Tensor:
        s = (sal.float() - 0.05).clamp(min=0.0)
        return self.mlp(torch.cat([s, self.chroma(s), vp.float().unsqueeze(-1)], -1))


HC_L, HC_BETA = -0.1, 2.0 / 3.0  # hard-concrete stretch and temperature (Louizos et al. 2018)


def gate_values(alpha: torch.Tensor, sample: bool = False, hc_r: float = 1.0):
    """Gate values and the quantity the sparsity term acts on, from the gate logits (hard-concrete gates).

    In training the gate is sampled and is exactly 0 or exactly 1 most of the time, so a reader cannot make up for a
    gate that is shut; the penalty is the probability of a non-zero gate. Without sampling it is the deterministic
    stretched sigmoid clamped to [0, 1]. ``hc_r = 1.0`` keeps the exact zeros and never clamps at the top."""
    if sample:
        u = torch.rand_like(alpha).clamp(1e-6, 1 - 1e-6)
        s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + alpha) / HC_BETA)
    else:
        s = torch.sigmoid(alpha)
    raw = (s * (hc_r - HC_L) + HC_L).clamp(max=1.0)
    g = raw.clamp(min=0.0)
    return g, torch.sigmoid(alpha - HC_BETA * math.log(-HC_L / hc_r))


class DualFusion(nn.Module):
    def __init__(self, d_llm: int = 3584, rho: float = 0.5, switch_hidden: int = 32, switch_dropout: float = 0.2,
                 switch_bias: float = 0.0, hc_r: float = 1.0, linear_switch: bool = False, q_meta: bool = False):
        super().__init__()
        self.d_llm, self.rho, self.hc_r, self.q_meta = d_llm, float(rho), float(hc_r), bool(q_meta)
        d_z = 5  # monophonic-readout peak, two level scalars, two jump / flux scalars
        self.mono_encoder = PitchRoPERelationalEncoder(d_in=d_z, d_model=512, d_llm=d_llm, num_layers=4,
                                                       include_pitch_height_stream=True, time_keep_pairs=2)
        self.mono_rel_gate = nn.Parameter(torch.zeros(1))
        self.mono_height_gate = nn.Parameter(torch.zeros(1))
        self.poly_encoder = PitchRoPERelationalEncoder(d_in=d_z, d_model=512, d_llm=d_llm, num_layers=4,
                                                       include_pitch_height_stream=False, time_keep_pairs=2,
                                                       salience_bins=N_BINS, salience_fmin_midi=12.0,
                                                       salience_bins_per_octave=24, salience_lags=48)
        self.poly_rel_gate = nn.Parameter(torch.zeros(1))
        self.poly_height_head = PolyHeightHead(d_llm)
        self.poly_height_gate = nn.Parameter(torch.zeros(1))
        # Advances the random stream so that everything created after this point (switch head, LoRA) is initialised
        # exactly as in the reported runs for the same seed.
        nn.Linear(d_llm, 1)
        if linear_switch:  # consolidated gate: a linear read-out of the question feature, loaded, never trained
            self.question_switch = nn.Sequential(nn.Linear(d_llm, 2))
        else:
            drop = float(switch_dropout)
            self.question_switch = nn.Sequential(*([nn.Dropout(drop)] if drop > 0 else []), nn.Linear(d_llm, switch_hidden),
                                                 nn.GELU(), nn.Linear(switch_hidden, 2))
        nn.init.zeros_(self.question_switch[-1].weight)
        nn.init.constant_(self.question_switch[-1].bias, float(switch_bias))
        self.q_encoder = None  # callable: list of question texts -> [n, d_llm]; attached by the caller
        self.last_gates = None  # [B, 2] of the last forward
        self.last_pen = None  # [B, 2], with gradient: what the sparsity term acts on
        self.q_sample = False  # sample the hard-concrete gates (the training loop sets it for its own forwards only)
        self.register_buffer("dir_final", torch.zeros(d_llm))  # mean direction of the audio tokens (scrubbed branch)
        self.inj_scale = 1.0  # host-scale calibration (RMS of the audio tokens), applied before the cap
        self.last_stats: Dict[str, torch.Tensor] = {}

    # ---- scrubbed branch: keep each frame's norm (onsets, energy), drop where it points (spectral / pitch content)
    @torch.no_grad()
    def set_scrub_dirs(self, split, n: int = 2000):
        idx = range(min(n, len(split)))
        m = torch.stack([split.d["enc_final"][i].float().mean(0) for i in idx]).mean(0)
        self.dir_final.copy_(m / m.norm())

    @staticmethod
    def _scrub(x: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        return x.norm(dim=-1, keepdim=True) * direction.to(x.dtype)

    def gate_params(self) -> List[nn.Parameter]:
        return [self.mono_rel_gate, self.mono_height_gate, self.poly_rel_gate, self.poly_height_gate]

    def gates(self) -> Dict[str, float]:
        return {"rel_mono": float(torch.tanh(self.mono_rel_gate)), "height": float(torch.tanh(self.mono_height_gate)),
                "rel_poly": float(torch.tanh(self.poly_rel_gate)), "height_poly": float(torch.tanh(self.poly_height_gate))}

    def q_gates(self, batch: Dict, device: str) -> torch.Tensor:
        """(gate_rel, gate_abs) per item from the question text alone. ``batch["q_texts"]`` if given (evaluation
        scripts whose batches carry no items), else the items' own question."""
        texts = batch.get("q_texts") or [Q.item_question(it) for it in batch["items"]]
        if self.q_encoder is None:
            raise RuntimeError("fusion.q_encoder is not attached (see question_switch.make_q_encoder)")
        if self.q_meta != bool(getattr(self.q_encoder, "meta", False)):
            raise RuntimeError("the question encoder mode differs from the config (q_meta)")
        q = self.q_encoder(texts).to(device).float()
        g, pen = gate_values(self.question_switch(F.layer_norm(q, (q.shape[-1],))), sample=self.q_sample, hc_r=self.hc_r)
        self.last_gates, self.last_pen = g, pen
        return g

    def forward(self, batch: Dict, device: str, scrub: bool = False, mute_poly_items=None, abs_override=None,
                scrub_keep_abs: bool = False) -> List[torch.Tensor]:
        """batch: enc_final, level, sal, voiced_p lists (and items / q_texts for the question switch).

        abs_override {position: (f0_h [L], sal_h [L, 192])}: counterfactual input of the absolute channels for these
        items; the relational streams always see the true track / field. ``scrub``: the host audio tokens are
        replaced by their per-frame norm times the mean direction. ``scrub_keep_abs``: with ``scrub``, keep the
        absolute channels on (note-naming items)."""
        enc = [e.to(device, non_blocking=True).float() for e in batch["enc_final"]]
        if scrub:
            enc = [self._scrub(e, self.dir_final) for e in enc]
        lens = [e.shape[0] for e in enc]
        B, T = len(enc), max(lens)
        base = torch.zeros(B, T, self.dir_final.numel(), device=device)
        vp = torch.zeros(B, T, device=device)
        level = torch.zeros(B, T, 2, device=device)
        sal = torch.zeros(B, T, N_BINS, device=device)
        key_ok = torch.zeros(B, T, dtype=torch.bool, device=device)
        for i, (e, L) in enumerate(zip(enc, lens)):
            base[i, :L] = e
            vp[i, :L] = batch["voiced_p"][i].to(device)
            level[i, :L] = batch["level"][i].to(device)
            sal[i, :L] = batch["sal"][i].to(device).float()
            key_ok[i, :L] = True
        mask = key_ok[:, None, None, :]
        # the monophonic stream reads the dominant peak of the salience field
        f0, vo, pk = field_track(sal, vp, return_peak=True)
        z = torch.cat([pk.unsqueeze(-1), level], -1)
        z = torch.cat([z, jump_features(f0, vo, sal)], -1)
        f0_h, sal_h = None, sal
        if abs_override:
            f0_h, sal_h = f0.clone(), sal.clone()
            for i, (fh, sh) in abs_override.items():
                f0_h[i, :lens[i]] = fh.to(device)
                sal_h[i, :lens[i]] = sh.to(device).float()
        rel_m, height = self.mono_encoder(z_invariant=z, log2_f0=f0, voicing=vo, attention_mask=mask,
                                          height_override_log2_f0=f0_h)
        rel_p, _ = self.poly_encoder(z_invariant=z, log2_f0=f0, voicing=vp, attention_mask=mask, salience=sal)
        hn = base.norm(dim=-1, keepdim=True)
        use_abs = (not scrub) or scrub_keep_abs
        rel_mm, rel_pp = torch.tanh(self.mono_rel_gate) * rel_m, torch.tanh(self.poly_rel_gate) * rel_p
        zero = torch.zeros_like(rel_mm)
        abs_m = torch.tanh(self.mono_height_gate) * height if use_abs else zero
        abs_p = torch.tanh(self.poly_height_gate) * self.poly_height_head(sal_h, vp) if use_abs else zero
        w_m, w_p = route_weights(sal)
        rel_mm, rel_pp = rel_mm * w_m[..., None], rel_pp * w_p[..., None]
        if mute_poly_items is not None:  # the polyphonic stream is off for these items (scrubbed branch)
            keep = (1.0 - torch.tensor(mute_poly_items, dtype=rel_pp.dtype, device=device))[:, None, None]
            rel_pp, abs_p = rel_pp * keep, abs_p * keep
        # per-frame voicing masks
        rel_mm, abs_m, rel_pp, abs_p = rel_mm * vo[..., None], abs_m * vo[..., None], rel_pp * vp[..., None], abs_p * vp[..., None]
        rel, ab = (rel_mm + rel_pp) * self.inj_scale, (abs_m + abs_p) * self.inj_scale
        g = self.q_gates(batch, device)
        ab = ab * g[:, 1, None, None]
        # norm cap relative to the audio token norm, then the overall gate
        c = (self.rho * hn).clamp(min=1e-3)
        x = rel + ab
        nx = x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        inj = x * (c * torch.tanh(nx / c) / nx)
        inj = inj * g[:, 0, None, None]
        with torch.no_grad():  # per-sample monitors over real frames
            m = key_ok.float()
            ratio = (inj.norm(dim=-1) / hn.squeeze(-1).clamp(min=1e-6)) * m
            self.last_stats = {"ratio": ratio.sum(1) / m.sum(1)}
            if self.last_gates is not None and self.last_gates.shape[0] == B:
                self.last_stats["gate"], self.last_stats["gate_abs"] = self.last_gates[:, 0].detach(), self.last_gates[:, 1].detach()
        fused = base + inj
        return [fused[i, :L] for i, L in enumerate(lens)]


class Passthrough(nn.Module):
    """The audio tokens pass unchanged (base model, and the same-data SFT baseline)."""

    def forward(self, batch: Dict, device: str, **kw) -> List[torch.Tensor]:
        return [e.to(device, non_blocking=True).float() for e in batch["enc_final"]]

    def gates(self) -> Dict[str, float]:
        return {}


def build_fusion(cfg: Dict) -> nn.Module:
    """From a run's ``fusion_config.json`` (also used by the evaluation scripts)."""
    if cfg["method"] == "sft":
        return Passthrough()
    sw = cfg["question_switch"]
    f = DualFusion(d_llm=int(cfg["d_llm"]), rho=cfg["rho"], switch_hidden=sw["hidden"], switch_dropout=sw["dropout"],
                   switch_bias=sw["bias"], hc_r=sw["hc_r"], linear_switch=bool(sw.get("linear", False)),
                   q_meta=bool(sw.get("q_meta", False)))
    f.inj_scale = float(cfg.get("inj_scale", 1.0))
    return f
