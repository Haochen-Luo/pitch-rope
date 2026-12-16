"""Pitch-RoPE relational encoder.

Pitch enters the encoder as a rotation, not as an input feature. Queries, keys and values are rotated by phases that
are linear in log-frequency (a Shepard chroma helix plus multi-scale intervals), and the attention output is rotated
back. A score between two frames then depends on the *difference* of their log-frequencies only, so the relational
tokens are exactly invariant to a global key shift (``log2_f0 -> log2_f0 + delta``).

Two input modes share the same blocks:

* monophonic: one ``log2_f0`` per frame (unvoiced frames are filled by affine interpolation, which keeps the
  invariance across rests); the pitch phases are ``phi * omega``.
* polyphonic: a pitch-salience field ``p_t(phi)`` on a log-frequency grid. The Q/K pitch phases become the
  characteristic function ``c_t(w) = sum_phi p_t(phi) exp(i w phi)``; V and the output rotate by the field centroid.
  Within-frame structure enters as shift-invariant features: the lagged autocorrelation, the note count, the zero-lag
  energy and the third-order chroma bispectrum (which tells a chord from its mirror image).

A separate height channel (Fourier features of the log-frequency) carries the covariant absolute pitch.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def interpolate_unvoiced_f0(log2_f0: torch.Tensor, voicing: Optional[torch.Tensor], voicing_threshold: float = 0.5) -> torch.Tensor:
    """Piecewise-linearly interpolate ``log2_f0`` across unvoiced frames (``voicing < threshold``).

    A convex combination of shifted values is shifted by the same amount, so a global transposition shifts every
    frame, voiced or not, by exactly the same delta."""
    if voicing is None:
        return log2_f0

    bsz, seq_len = log2_f0.shape
    out = log2_f0.clone().float()
    mask = voicing >= voicing_threshold

    for b in range(bsz):
        voiced_idx = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
        if voiced_idx.numel() == 0:
            out[b].zero_()
            continue
        if voiced_idx.numel() == seq_len:
            continue

        first_v = int(voiced_idx[0].item())
        last_v = int(voiced_idx[-1].item())
        if first_v > 0:
            out[b, :first_v] = out[b, first_v]
        if last_v < seq_len - 1:
            out[b, last_v + 1:] = out[b, last_v]

        for k in range(voiced_idx.numel() - 1):
            i0 = int(voiced_idx[k].item())
            i1 = int(voiced_idx[k + 1].item())
            if i1 > i0 + 1:
                steps = i1 - i0
                weights = torch.linspace(0.0, 1.0, steps + 1, device=log2_f0.device, dtype=torch.float32)[1:-1]
                out[b, i0 + 1:i1] = (1.0 - weights) * out[b, i0] + weights * out[b, i1]

    return out.to(log2_f0.dtype)


def apply_paired_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Apply the 2D planar rotation rho(g) (or rho(g)^-1 when ``inverse``) to consecutive channel pairs."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    if inverse:
        out_even = x_even * cos + x_odd * sin
        out_odd = -x_even * sin + x_odd * cos
    else:
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class PitchRoPEFrequencySchedule(nn.Module):
    """Composite (time, Shepard chroma, multi-scale interval) rotary phases."""

    def __init__(self, head_dim: int = 64, time_pairs: int = 8, chroma_helix_pairs: int = 8, interval_pairs: int = 16,
                 time_base: float = 10000.0, min_interval_omega: float = math.pi / 4.0,
                 max_interval_omega: float = 24.0 * math.pi, time_keep_pairs: Optional[int] = None) -> None:
        super().__init__()
        if (time_pairs + chroma_helix_pairs + interval_pairs) * 2 != head_dim:
            raise ValueError(f"2 * ({time_pairs} + {chroma_helix_pairs} + {interval_pairs}) != head_dim ({head_dim})")
        self.head_dim = head_dim
        self.time_pairs = time_pairs
        self.chroma_helix_pairs = chroma_helix_pairs
        self.interval_pairs = interval_pairs

        time_freqs = (1.0 / (time_base ** (torch.arange(0, time_pairs, dtype=torch.float32) / time_pairs))
                      if time_pairs > 0 else torch.empty(0, dtype=torch.float32))
        if time_keep_pairs is not None and time_pairs > 0:
            time_freqs = time_freqs.clone()
            time_freqs[time_keep_pairs:] = 0.0  # low-frequency time pairs carry no position
        chroma_freqs = (2.0 * math.pi * torch.arange(1, chroma_helix_pairs + 1, dtype=torch.float32)
                        if chroma_helix_pairs > 0 else torch.empty(0, dtype=torch.float32))
        interval_freqs = (torch.exp(torch.linspace(math.log(min_interval_omega), math.log(max_interval_omega),
                                                   steps=interval_pairs, dtype=torch.float32))
                          if interval_pairs > 0 else torch.empty(0, dtype=torch.float32))
        self.register_buffer("time_freqs", time_freqs, persistent=False)
        self.register_buffer("chroma_freqs", chroma_freqs, persistent=False)
        self.register_buffer("interval_freqs", interval_freqs, persistent=False)

    def forward(self, interp_log2_f0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(cos, sin) tables [B, 1, T, head_dim // 2] from the continuous interpolated log2_f0."""
        bsz, seq_len = interp_log2_f0.shape
        device = interp_log2_f0.device
        frame_positions = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
        phi = interp_log2_f0.to(torch.float32)
        phases = []
        if self.time_pairs > 0:
            phases.append(frame_positions.unsqueeze(-1) * self.time_freqs)
        if self.chroma_helix_pairs > 0:
            phases.append(phi.unsqueeze(-1) * self.chroma_freqs)
        if self.interval_pairs > 0:
            phases.append(phi.unsqueeze(-1) * self.interval_freqs)
        theta = torch.cat(phases, dim=-1).unsqueeze(1)
        return torch.cos(theta), torch.sin(theta)


class PairedValuePitchRoPEAttention(nn.Module):
    """Self-attention with the rotation applied to Q, K and V and the inverse rotation on the output.

    The time phases rotate Q and K only; V and the output are rotated by the pitch
    phases alone."""

    def __init__(self, d_model: int = 1024, num_heads: int = 16, time_pairs: int = 8, chroma_helix_pairs: int = 8,
                 interval_pairs: int = 16, time_keep_pairs: Optional[int] = None) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.time_pairs = time_pairs
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope_schedule = PitchRoPEFrequencySchedule(head_dim=self.head_dim, time_pairs=time_pairs,
                                                        chroma_helix_pairs=chroma_helix_pairs, interval_pairs=interval_pairs,
                                                        time_keep_pairs=time_keep_pairs)

    def forward(self, x: torch.Tensor, interp_log2_f0: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                qk_pitch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope_schedule(interp_log2_f0=interp_log2_f0)
        # V / output: pitch phases only
        cos_v = torch.cat([torch.ones_like(cos[..., : self.time_pairs]), cos[..., self.time_pairs:]], dim=-1)
        sin_v = torch.cat([torch.zeros_like(sin[..., : self.time_pairs]), sin[..., self.time_pairs:]], dim=-1)
        cos_qk, sin_qk = cos, sin
        if qk_pitch is not None:  # polyphonic: Q/K pitch pairs multiply by the field's characteristic function
            re, im = qk_pitch  # [B, 1, T, pitch pairs]
            cos_qk = torch.cat([cos[..., : self.time_pairs], re.to(cos.dtype)], dim=-1)
            sin_qk = torch.cat([sin[..., : self.time_pairs], im.to(sin.dtype)], dim=-1)

        q_rot = apply_paired_rotary(q.float(), cos_qk, sin_qk, inverse=False).to(orig_dtype)
        k_rot = apply_paired_rotary(k.float(), cos_qk, sin_qk, inverse=False).to(orig_dtype)
        v_rot = apply_paired_rotary(v.float(), cos_v, sin_v, inverse=False).to(orig_dtype)

        attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v_rot, attn_mask=attention_mask, dropout_p=0.0)
        attn_out = apply_paired_rotary(attn_out.float(), cos_v, sin_v, inverse=True).to(orig_dtype)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(attn_out)


class PitchRoPEBlock(nn.Module):
    """Pre-RMSNorm transformer block with Pitch-RoPE attention and a SwiGLU MLP."""

    def __init__(self, d_model: int = 1024, num_heads: int = 16, time_pairs: int = 8, chroma_helix_pairs: int = 8,
                 interval_pairs: int = 16, mlp_ratio: float = 2.667, time_keep_pairs: Optional[int] = None) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = PairedValuePitchRoPEAttention(d_model=d_model, num_heads=num_heads, time_pairs=time_pairs,
                                                  chroma_helix_pairs=chroma_helix_pairs, interval_pairs=interval_pairs,
                                                  time_keep_pairs=time_keep_pairs)
        self.norm2 = nn.RMSNorm(d_model)
        hidden_dim = int(d_model * mlp_ratio)
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, interp_log2_f0: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                qk_pitch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), interp_log2_f0=interp_log2_f0, attention_mask=attention_mask, qk_pitch=qk_pitch)
        h = self.norm2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class FourierPitchHeightEmbedding(nn.Module):
    """Frame-wise Fourier embedding of pitch height (the covariant coordinate).

    Bands: 4 sub-octave register bands, the 12 chroma harmonics 2 pi k (exactly octave-periodic, so pitch class
    carries over to unseen octaves) and 4 cent bands. No temporal smoothing."""

    def __init__(self, d_out: int = 3584) -> None:
        super().__init__()
        freqs = torch.tensor([0.25, 0.5, 1.0, 1.5] + [2.0 * k for k in range(1, 13)] + [36.0, 48.0, 72.0, 96.0],
                             dtype=torch.float32) * math.pi
        num_bands = freqs.numel()
        self.register_buffer("freqs", freqs, persistent=False)
        # input: sin/cos Fourier bands + raw log2_f0 + voicing
        self.mlp = nn.Sequential(nn.Linear(2 * num_bands + 2, d_out // 4), nn.SiLU(), nn.Linear(d_out // 4, d_out))

    def forward(self, interp_log2_f0: torch.Tensor, voicing: torch.Tensor) -> torch.Tensor:
        phi = interp_log2_f0.float()
        angles = phi.unsqueeze(-1) * self.freqs
        feat = torch.cat([torch.sin(angles), torch.cos(angles), phi.unsqueeze(-1), voicing.float().unsqueeze(-1)], dim=-1)
        return self.mlp(feat)


# --------------------------------------------------------------------------------------------------
# Salience-field features (polyphonic mode)
# --------------------------------------------------------------------------------------------------
SALIENCE_FLOOR = 0.05  # sigmoid floor of empty bins, removed before normalising
NOTE_MASS = 1.75  # salience mass of one isolated note (Gaussian bump, sigma 0.7 bins): mass / NOTE_MASS ~ note count
N_FIELD_SCALARS = 2  # appended invariant scalars: ~note count, zero-lag energy
E0_ONE_NOTE = 0.405  # zero-lag energy sum(p^2) of one isolated normalised note bump
BISPEC_KMAX = 6  # chroma bispectrum over harmonics 1 <= k1 <= k2 <= 6 (so k1 + k2 <= 12)
BISPEC_PAIRS = [(a, b) for a in range(1, BISPEC_KMAX + 1) for b in range(a, BISPEC_KMAX + 1)]  # 21 pairs
N_BISPEC_FEATS = 2 * len(BISPEC_PAIRS) + 1  # Re and Im of each pair, plus the skewness of log-frequency


def chroma_bispectrum_features(prob: torch.Tensor, phi_bins: torch.Tensor, e0: torch.Tensor, on: torch.Tensor):
    """Third-order invariants of a normalised salience field prob [B, T, F] (phi in octaves).

    Second-order features (|c(w)|^2, the lag autocorrelation) are the interval content of the field, which a chord
    shares with its mirror image: major and minor, dominant seventh and half-diminished, sus2 and sus4 look alike to
    them. The chroma bispectrum B(k1, k2) = c_k1 c_k2 conj(c_{k1+k2}), c_k = sum_b p_b exp(i 2 pi k phi_b), keeps
    transposition invariance and octave equivalence, but a mirror image conjugates it (Im B changes sign). The
    standardised third central moment of log-frequency (also shift-invariant, reflection-odd) carries the orientation
    of the voicing in linear pitch. Scaled by e0^1.5 so the features are O(1) whatever the note count.
    Returns [B, T, N_BISPEC_FEATS], zero on silent frames."""
    ks = torch.arange(1, 2 * BISPEC_KMAX + 1, device=prob.device, dtype=torch.float32)
    ang = 2.0 * math.pi * phi_bins.float()[:, None] * ks[None, :]  # [F, 12]
    cr, ci = prob @ torch.cos(ang), prob @ torch.sin(ang)  # c_1 .. c_12
    i1 = torch.tensor([a - 1 for a, _ in BISPEC_PAIRS], device=prob.device)
    i2 = torch.tensor([b - 1 for _, b in BISPEC_PAIRS], device=prob.device)
    i3 = torch.tensor([a + b - 1 for a, b in BISPEC_PAIRS], device=prob.device)
    ar, ai, br, bi, er, ei = cr[..., i1], ci[..., i1], cr[..., i2], ci[..., i2], cr[..., i3], ci[..., i3]
    xr, xi = ar * br - ai * bi, ar * bi + ai * br  # c_k1 c_k2
    bre, bim = xr * er + xi * ei, xi * er - xr * ei  # ... times conj(c_{k1+k2})
    scale = e0.clamp(min=1e-6) ** 1.5
    phi = phi_bins.float()
    dev = phi - (prob * phi).sum(-1, keepdim=True)
    var = (prob * dev ** 2).sum(-1, keepdim=True)
    skew = (prob * dev ** 3).sum(-1, keepdim=True) / var.clamp(min=(1.0 / 12.0) ** 2) ** 1.5
    out = torch.cat([bre / scale, bim / scale, skew], -1)
    return torch.where(on, out, torch.zeros_like(out))


def salience_field_features(salience: torch.Tensor, phi_bins: torch.Tensor, omegas: torch.Tensor, voicing: torch.Tensor,
                            n_lags: int, voicing_threshold: float = 0.5):
    """salience [B, T, F] >= 0 on bins at log2 positions phi_bins [F]; omegas [P].

    Returns (re, im) of the characteristic function c_t(w) [B, T, P], the centroid phi_bar [B, T], the per-frame
    shift-invariant features [B, T, n_lags + 2 + N_BISPEC_FEATS] (lag autocorrelation, note count, zero-lag energy,
    chroma bispectrum with skewness) and the sounding mask [B, T]. Frames with voicing < threshold (or no salience)
    get c = 0, a = 0, phi_bar = 0 (callers interpolate phi_bar across them with the mask)."""
    sal = (salience.float() - SALIENCE_FLOOR).clamp(min=0.0)
    mass1, e0_one = NOTE_MASS, E0_ONE_NOTE
    tot = sal.sum(-1, keepdim=True)
    on = (voicing.float().unsqueeze(-1) >= voicing_threshold) & (tot > 1e-6)
    prob = torch.where(on, sal / tot.clamp(min=1e-6), torch.zeros_like(sal))
    ang = phi_bins.float()[:, None] * omegas.float()[None, :]  # [F, P]
    re = prob @ torch.cos(ang)
    im = prob @ torch.sin(ang)
    phi_bar = (prob * phi_bins.float()).sum(-1)
    e0 = (prob * prob).sum(-1, keepdim=True)  # zero-lag energy (~ 1 / note count)
    lags = [(prob[..., :-d] * prob[..., d:]).sum(-1) for d in range(1, n_lags + 1)]
    ac = torch.stack(lags, -1) if lags else prob.new_zeros(prob.shape[:-1] + (0,))
    ac = ac / e0.clamp(min=1e-6)  # correlation coefficients in [0, 1], same scale whatever the note count
    count = torch.where(on, tot / mass1, torch.zeros_like(tot))
    scale_e0 = e0_one / count.clamp(min=0.5)
    bf = chroma_bispectrum_features(prob, phi_bins, scale_e0, on)
    feats = torch.cat([ac, count, e0, bf], -1)
    return re, im, phi_bar, feats, on.squeeze(-1).float()


class PitchRoPERelationalEncoder(nn.Module):
    """Invariant relational stream (+ optional covariant height stream).

    ``salience_bins == 0``: monophonic input (``log2_f0`` per frame). ``salience_bins > 0``: polyphonic input (a
    salience field per frame, with the chroma bispectrum among the invariant features)."""

    def __init__(self, d_in: int = 16, d_model: int = 512, d_llm: int = 3584, num_layers: int = 4, num_heads: int = 8,
                 time_pairs: int = 8, chroma_helix_pairs: int = 8, interval_pairs: int = 16,
                 include_pitch_height_stream: bool = True, time_keep_pairs: Optional[int] = None, salience_bins: int = 0,
                 salience_fmin_midi: float = 12.0, salience_bins_per_octave: int = 24, salience_lags: int = 48) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.time_pairs = time_pairs
        self.salience_bins = salience_bins
        self.salience_lags = salience_lags if salience_bins else 0
        self.salience_extra = (self.salience_lags + N_FIELD_SCALARS + N_BISPEC_FEATS) if salience_bins else 0
        if salience_bins:  # log2(f / 440 Hz) of each salience bin
            phi = (salience_fmin_midi + torch.arange(salience_bins, dtype=torch.float32) * 12.0 / salience_bins_per_octave
                   - 69.0) / 12.0
            self.register_buffer("salience_phi", phi, persistent=False)
        # explicit voicing as an invariant channel (+1 dim), plus the field features
        self.in_proj = nn.Linear(d_in + 1 + self.salience_extra, d_model)
        self.blocks = nn.ModuleList([
            PitchRoPEBlock(d_model=d_model, num_heads=num_heads, time_pairs=time_pairs, chroma_helix_pairs=chroma_helix_pairs,
                           interval_pairs=interval_pairs, time_keep_pairs=time_keep_pairs)
            for _ in range(num_layers)])
        self.out_norm = nn.RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_llm)
        self.include_pitch_height_stream = include_pitch_height_stream
        if include_pitch_height_stream:
            self.height_embed = FourierPitchHeightEmbedding(d_out=d_llm)

    def forward(self, z_invariant: torch.Tensor, log2_f0: torch.Tensor, voicing: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None, height_override_log2_f0: Optional[torch.Tensor] = None,
                salience: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Key-invariant ``rel_tokens`` and key-covariant ``height_tokens`` (both [B, T, d_llm]).

        ``attention_mask``: bool key mask broadcastable to [B, H, T, T] (True = attend). ``salience`` [B, T, bins]:
        polyphonic mode; ``log2_f0`` is then ignored and the field's centroid is used."""
        if voicing is None:
            voicing = torch.ones_like(log2_f0)

        qk_pitch = None
        feats = [z_invariant, voicing.to(z_invariant.dtype).unsqueeze(-1)]
        if self.salience_bins:
            if salience is None:
                raise ValueError("this encoder was built for a salience field; pass salience=[B, T, F]")
            sched = self.blocks[0].attn.rope_schedule
            omegas = torch.cat([sched.chroma_freqs, sched.interval_freqs])
            re, im, phi_bar, ac, on = salience_field_features(salience, self.salience_phi, omegas, voicing, self.salience_lags)
            log2_f0 = interpolate_unvoiced_f0(phi_bar, voicing=on)  # centroid, carried across silent frames
            qk_pitch = (re.unsqueeze(1), im.unsqueeze(1))
            feats.append(ac.to(z_invariant.dtype))
        interp_f0 = interpolate_unvoiced_f0(log2_f0, voicing=voicing)
        x_in = torch.cat(feats, dim=-1)

        h = self.in_proj(x_in)
        for blk in self.blocks:
            h = blk(h, interp_log2_f0=interp_f0, attention_mask=attention_mask, qk_pitch=qk_pitch)
        rel_tokens = self.out_proj(self.out_norm(h))

        height_tokens = None
        if self.include_pitch_height_stream:
            h_f0 = (interpolate_unvoiced_f0(height_override_log2_f0, voicing=voicing)
                    if height_override_log2_f0 is not None else interp_f0)
            height_tokens = self.height_embed(h_f0, voicing=voicing).to(rel_tokens.dtype)
        return rel_tokens, height_tokens
